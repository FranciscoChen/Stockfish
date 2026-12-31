// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "../position.h"
#include "layers.h"

#ifndef ARMY_HALF
#define ARMY_HALF 224
#endif

namespace trial {
using namespace Stockfish;
using namespace Stockfish::Attacks;
constexpr int N=ARMY_HALF, Products=4*N;
static_assert(N%16==0);
inline Bitboard ahead(Bitboard b,int c) { return c ? b>>8 : b<<8; }
inline Bitboard adjacent(Bitboard b) { return ((b&~FileABB)>>1)|((b&~FileHBB)<<1); }
inline Bitboard road(Bitboard b,int c) {
    if (c) { b|=b>>8; b|=b>>16; b|=b>>32; }
    else   { b|=b<<8; b|=b<<16; b|=b<<32; }
    return ahead(b,c);
}

// Expand bitboards into bytes indexed by square. Each plane is an
// independent presence bit, including both kings and through attacks.
template<int K> inline void pack(const Bitboard (&planes)[K],u8* codes) {
    static_assert(K<=8);
#if TRIAL_SIMD
    const auto pick=_mm256_setr_epi8(0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,
                                     2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3);
    const auto bits=_mm256_set1_epi64x(int64_t(0x8040201008040201ULL));
    for (int h:{0,1}) {
        auto z=_mm256_setzero_si256();
        for (int k=0;k<K;++k) {
            auto b=_mm256_shuffle_epi8(_mm256_set1_epi32(int(planes[k]>>(32*h))),pick);
            auto on=_mm256_cmpeq_epi8(_mm256_and_si256(b,bits),bits);
            z=_mm256_or_si256(z,_mm256_and_si256(on,_mm256_set1_epi8(char(1<<k))));
        }
        write32(codes+32*h,z);
    }
#else
    for(int q=0;q<64;++q) {
        int x=0;
        for(int k=0;k<K;++k) x|=((planes[k]>>q)&1)<<k;
        codes[q]=u8(x);
    }
#endif
}

struct alignas(32) Army {
    i16 x[2*N];
    template<int Sign> void change(const i8* delta) {
        static_assert(Sign==1 || Sign==-1);
#if TRIAL_SIMD
        static_assert(2*N%16==0);
        for(int k=0;k<2*N;k+=16) {
            const auto v=read32(x+k), w=_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(delta+k)));
            write32(x+k,Sign==1 ? _mm256_add_epi16(v,w) : _mm256_sub_epi16(v,w));
        }
#else
        for(int k=0;k<2*N;++k) x[k]+=Sign*delta[k];
#endif
    }
};

struct Pawns {
    Bitboard low[2],high[2],passed[2],open[2];
    Sum links[2];
};
struct State {
    Army army[2];
    Bitboard pieces[2][7];
    Pawns pawns;
};

struct alignas(32) Context {
    // All square indices are absolute. Rows of a learned table are then
    // selected in the player's perspective. In each map, slot 0 is us.
    u8 direct[2][64], through[64], route[64];
    Bitboard all[2], moves[64], twice[2][6];
    alignas(32) u8 products[Products], h[4*Width];
};

struct ValueWeights {
    // One embedding per piece and per opposing king. The same row is used
    // from either colour's home rank.
    i8 piece[6*64][2*N], opponent[64][2*N];
    // Six ranks, two colours. Only neighbours on the same/adjacent
    // file can be linked. There are 66 pairs per file and 144 per gap.
    Row pair[8*66+7*144], runner[2*48*8];
    // N, B, R, Q, K have at most 8, 13, 14, 27, 8 destinations.
    static constexpr int roomStart[]={0,0,0,9,23,38,66};
    Row room[2*75*64], extra[18*64];
    Row force[6*11*11], clock[100], rights[4*8], ep[8];
    // The local term is factored over the square, the two armies' direct
    // reach, and the two armies' lines behind the first blocker. The last
    // two bits of the line index locate blockers on each king's rays.
    Row control[64*64], line[256];
    Row site[(12+4+16)*64];
    // A directed contact keeps the individual attacker's piece and square.
    // The second bank is used when that piece is itself under attack.
    // Targets share the existing site embeddings, including pawn status.
    Row source[2*12*64];
    struct Stage {
        Dense<Products> first;
        Dense<Width> deep[3];
        i8 out[4*Width];
        i32 bias;
    } stage[8];
    void init(Seed& rng) {
        rng.fill(piece,-13,13);
        rng.fill(opponent,-12,28);
        rng.rows(pair,-3,3); rng.rows(runner,-6,6);
        rng.rows(room,-4,4); rng.rows(extra,-4,4);
        rng.rows(force,-9,9); rng.rows(clock,-4,4);
        rng.rows(rights,-4,4); rng.rows(ep,-4,4);
        rng.rows(control,-8,8); rng.rows(line,-8,8); rng.rows(site,-15,15);
        for(auto& s:stage) {
            s.first.init(rng);
            for(auto& m:s.deep) m.init(rng);
            rng.fill(s.out,-32,32);
            s.bias=rng(-1500,1500);
        }
        // Keep every original random weight identical for matched replays.
        rng.rows(source,-4,4);
    }

    // Only recalculate pawn links when the pawn bitboards change. A pawn
    // and its neighbour are one unordered pair in the mover's frame.
    void pawns(Pawns& d,Bitboard wp,Bitboard bp) const {
        const Bitboard p[]={wp,bp};
        for(int c:{0,1}) {
            const Bitboard stop=road(p[c^1],c^1);
            d.passed[c]=p[c]&~(stop|adjacent(stop));
            d.open[c]=p[c]&~stop;
            const auto broad=[](Bitboard b) { return b|adjacent(b); };
            const auto pass=broad(road(d.passed[c],c));
            const auto free=broad(road(d.open[c]&~d.passed[c],c));
            const auto blocked=road(p[c]&~d.open[c],c);
            d.high[c]=pass|free;
            d.low[c]=pass|(blocked&~free);
        }
        d.links[0]={}; d.links[1]={};
        for(Bitboard b=wp|bp;b;) {
            const int a=pop_lsb(b);
            const auto file=FileABB<<(a&7);
            for(Bitboard rest=b&(file|adjacent(file));rest;) {
                const int t=pop_lsb(rest);
                for(int c:{0,1}) {
                    auto id=[&](int q){return int((bp>>q&1)^c)*6+(q/8^(7*c))-1;};
                    int x=id(a),y=id(t),fileA=a%8,fileB=t%8;
                    int hi=std::max(x,y);
                    int row=fileA==fileB ? fileA*66+hi*(hi-1)/2+std::min(x,y)
                          : 8*66+(fileA<fileB ? (fileA*12+x)*12+y : (fileB*12+y)*12+x);
                    d.links[c].add(pair[row]);
                }
            }
        }
    }
    // prev may be any position's state, d itself included; null: from nothing.
    void advance(State& d,const State* prev,const Position& p) const {
        const Bitboard was[]={prev?prev->pieces[0][PAWN]:0,prev?prev->pieces[1][PAWN]:0};
        for(int c:{0,1}) {
            Army& a=d.army[c];
            if (!prev) a={};
            else if (prev!=&d) a=prev->army[c];
            for(int t=PAWN;t<=KING;++t) {
                const auto before=prev?prev->pieces[c][t]:0;
                const auto after=d.pieces[c][t]=p.pieces(Color(c),PieceType(t));
                if (before==after) continue;
                const auto row=[&](int q)->const i8* {return piece[(t-1)*64+(q^(56*c))];};
                for(auto b=before&~after;b;) a.change<-1>(row(pop_lsb(b)));
                for(auto b=after&~before;b;) a.change<1>(row(pop_lsb(b)));
            }
        }
        const auto wp=d.pieces[0][PAWN],bp=d.pieces[1][PAWN];
        if (prev && wp==was[0] && bp==was[1]) {
            if (prev!=&d) d.pawns=prev->pawns;
        }
        else pawns(d.pawns,wp,bp);
    }

    void cross(const State& s,int us,u8* out) const {
        const int them=us^1;
        const i8* a=opponent[int(lsb(s.pieces[them][KING]))^(56*us)];
        const i8* b=opponent[int(lsb(s.pieces[us][KING]))^(56*them)];
#if TRIAL_SIMD
        for(int j=0;j<N;j+=16) {
            auto half=[&](int c,const i8* w,int k){
                auto r=_mm_loadu_si128(reinterpret_cast<const __m128i*>(w+k));
                auto h=_mm256_add_epi16(read32(s.army[c].x+k),_mm256_cvtepi8_epi16(r));
                return _mm256_min_epi16(_mm256_max_epi16(h,_mm256_setzero_si256()),_mm256_set1_epi16(127));
            };
            auto save=[&](int z,__m256i x,__m256i y){
                auto v=_mm256_srli_epi16(_mm256_mullo_epi16(x,y),7);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(out+z*N+j),
                    _mm_packus_epi16(_mm256_castsi256_si128(v),_mm256_extracti128_si256(v,1)));
            };
            auto x=half(us,a,j),y=half(them,b,j),l=half(us,a,j+N),r=half(them,b,j+N);
            save(0,x,l); save(1,x,r); save(2,y,l); save(3,y,r);
        }
#else
        for(int z=0;z<4;++z) for(int j=0;j<N;++j) {
            auto h=[&](int i,int k){return std::clamp(s.army[us^i].x[k]+(i?b:a)[k],0,127);};
            out[z*N+j]=u8(h(z/2,j)*h(z%2,j+N)/128);
        }
#endif
    }

    Bitboard map(const Position& p,const State& s,Context& ctx,Sum& f) const {
        const Color us=p.side_to_move();
        const int flip=56*us;
        const auto occ=p.pieces();
        Bitboard lines[8]{}, near=0;
        for(int side:{0,1}) {
            const Color c=Color(us^side);
            Bitboard hit[6]{};
            ctx.all[side]=0;
            auto add=[&](Bitboard mask,Bitboard& seen,int id) {
                // A second (or promoted third) piece of the same kind
                // contributes once more, even though its type bit is set.
                for (auto again=mask&seen;again;)
                    f.add(extra[64*(side*9+id)+(int(pop_lsb(again))^flip)]);
                seen|=mask;
            };
            for(int t=PAWN;t<=KING;++t) {
                ctx.twice[side][t-1]=0;
                for(Bitboard b=s.pieces[c][t];b;) {
                    Square q=pop_lsb(b);
                    const auto a=t==PAWN ? attacks_bb(PAWN,q,c) : attacks_bb(PieceType(t),q,occ);
                    ctx.moves[q]=a;
                    ctx.twice[side][t-1]|=hit[t-1]&a;
                    add(a,hit[t-1],t-1);
                    if (t>=BISHOP && t<=QUEEN) {
                        auto behind=attacks_bb(PieceType(t),q,occ^(a&occ))&~a;
                        add(behind,lines[3*side+t-BISHOP],t+3);
                    }
                }
                ctx.all[side]|=hit[t-1];
            }
            lines[6+side]=p.blockers_for_king(c);
            near|=hit[KING-1];
            pack(hit,ctx.direct[side]);
        }
        pack(lines,ctx.through);
        auto& a=s.pawns;
        const Bitboard roads[]={a.low[us],a.high[us],a.low[~us],a.high[~us]};
        pack(roads,ctx.route);
        return occ|near|roads[0]|roads[1]|roads[2]|roads[3];
    }

    // Sum channel-wise products before pooling locations. A rook attack and
    // a defender on the same square can interact before either reaches the
    // board vector. The largest possible lane sum is 64 * 31 * (8+8).
    void local(const Position& p,const State& s,const Context& ctx,Bitboard targets,Sum& f, uint16_t* sites) const {
        const int us=p.side_to_move();
        Sum total{};
        while(targets) {
            const Square q=pop_lsb(targets);
            const Piece pc=p.piece_on(q);
            int k;
            if (pc==NO_PIECE) k=16+ctx.route[q];
            else {
                int side=color_of(pc)^us;
                k=side*6+type_of(pc)-1;
                if (type_of(pc)==PAWN && (s.pawns.open[color_of(pc)]&q))
                    k=12+side*2+bool(s.pawns.passed[color_of(pc)]&q);
            }
            const int index=k*64+(int(q)^(us*56));
            sites[q]=uint16_t(index);
            const auto& u=site[index];
            const auto& v=control[ctx.direct[0][q]+64*ctx.direct[1][q]];
            const auto& w=line[ctx.through[q]];
            for(int i=0;i<Width;++i) total.x[i]+=u.w[i]*(v.w[i]+w.w[i]);
        }
        for(int i=0;i<Width;++i) f.x[i]+=total.x[i]>>4;
    }

    void other(const Position& p,const State& s,const Context& ctx,Sum& f,const uint16_t* sites) const {
        // At most eight occupied targets per man (a slider stops at the
        // first occupied square per ray). 32*8*4*31 fits int16. Pool the
        // two branches separately so their individual rounding is stable.
        const auto occupied=p.pieces();
        Sum links{};
        const auto us=p.side_to_move();
        const int flip=56*us;
        for(int side:{0,1}) {
            const Color c=Color(us^side);
            const auto good=~(p.pieces(c)|ctx.all[1-side]);
            for(int t=PAWN;t<=KING;++t)
                for(auto b=s.pieces[c][t];b;) {
                    const Square q=pop_lsb(b);
                    const int from=int(q)^flip;
                    const Bitboard attacks=ctx.moves[q];
                    if (t!=PAWN) {
                        const int n=popcount(attacks&good);
                        f.add(room[(side*75+roomStart[t]+n)*64+from]);
                    }
                    auto targets=attacks&occupied;
                    if (!targets) continue;
                    const int exposed=bool(ctx.all[1-side]&q);
                    const auto& src=source[64*(12*exposed+6*side+t-1)+from];
                    do {
                        const auto& dst=site[sites[pop_lsb(targets)]];
                        for(int i=0;i<Width;++i) links.x[i]+=src.w[i]*dst.w[i];
                    } while(targets);
                }
            const int king=int(p.square<KING>(~c))^(56*c);
            for (auto b=s.pawns.passed[c];b;) {
                const int q=int(pop_lsb(b))^(56*c);
                int distance=std::max(std::abs(king%8-q%8),7-king/8);
                f.add(runner[(side*48+q-8)*8+distance]);
            }
        }
        for(int i=0;i<Width;++i) f.x[i]+=links.x[i]>>4;
        constexpr Bitboard dark=0xaa55aa55aa55aa55ULL;
        const auto counts=[&](int i,PieceType t,Bitboard area) {
            int a=std::min(10,popcount(s.pieces[us][t]&area));
            int b=std::min(10,popcount(s.pieces[~us][t]&area));
            f.add(force[i*121+a*11+b]);
        };
        counts(0,PAWN,~0ULL); counts(1,KNIGHT,~0ULL);
        counts(2,BISHOP,us?~dark:dark); counts(3,BISHOP,us?dark:~dark);
        counts(4,ROOK,~0ULL); counts(5,QUEEN,~0ULL);
        f.add(clock[std::min(p.rule50_count(),99)]);
        if (p.ep_square()!=SQ_NONE) f.add(ep[file_of(p.ep_square())]);
        if (p.can_castle(ANY_CASTLING)) for (int i=0;i<4;++i) {
            auto cr=CastlingRights(1<<(i^(2*us)));
            if (p.can_castle(cr)) f.add(rights[8*i+file_of(p.castling_rook_square(cr))]);
        }
    }

    int evaluate(const State& s,const Position& p,Context& ctx) const {
        Sum facts=s.pawns.links[p.side_to_move()];
        auto targets=map(p,s,ctx,facts);
        uint16_t sites[64]; // local fills every occupied square, the only entries other reads
        local(p,s,ctx,targets,facts,sites);
        other(p,s,ctx,facts,sites);
        cross(s,p.side_to_move(),ctx.products);
        const auto& phase=stage[(popcount(p.pieces())-1)/4];
        phase.first.forward<true>(ctx.products,ctx.h,&facts);
        for (int j=0;j<3;++j) phase.deep[j].forward(ctx.h+j*Width,ctx.h+(j+1)*Width);
        return phase.bias+dot<4*Width>(ctx.h,phase.out);
    }
};
} // namespace trial
