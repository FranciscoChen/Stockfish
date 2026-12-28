// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "board.h"
#include <bit>

#ifndef POLICY_DETAIL
#define POLICY_DETAIL 1
#endif

namespace trial {
static_assert(POLICY_DETAIL>=0 && POLICY_DETAIL<=2);
// Move-specific facts are added to one shared position query. A losing
// exchange is evidence for one move only, never a veto or a value input.
struct PolicyWeights {
    Dense<4*Width> board;
    Row origin[6*64], destination[6*64], leaving[4096], arriving[4096];
    Row lines[256], event[6*7*4], special[7*64];
#if POLICY_DETAIL
    Row changes[6*(POLICY_DETAIL==2?16:256)];
#endif
    Row out;

    void init(Seed& rng) {
        board.init(rng);
        rng.rows(origin,-10,10); rng.rows(destination,-10,10);
        rng.rows(leaving,-10,10); rng.rows(arriving,-10,10);
        rng.rows(lines,-10,10); rng.rows(event,-10,10);
        rng.rows(special,-10,10);
#if POLICY_DETAIL
        rng.rows(changes,-10,10);
#endif
        rng.fill(out.w,-48,48);
    }

    // Compile the first two recapture bounds. A bit says which ray or
    // pin would invalidate the shortcut. One is reserved for "ask SEE".
    enum { Consult=1, EnemyPin=2, OurLine=4, EnemyLine=8, OurPin=16, Loss=32 };
    struct Verdicts {
        u8 at[8][8][8][8]{};
        constexpr Verdicts() {
            for(int t=1;t<=6;++t) for(int v=0;v<=6;++v)
                for(int a=0;a<7;++a) for(int d=0;d<7;++d) {
                    const int s=PieceValue[t]-PieceValue[v];
                    at[t][v][a][d]=s<=0 ? 0
                        : a==6 ? EnemyLine
                        : d==6 ? EnemyPin|OurLine|EnemyLine|Loss
                        : a<5 && PieceValue[a+1]<s ? EnemyPin|Loss
                        : a<5 && d<5 && PieceValue[a+1]>=s+PieceValue[d+1] ? EnemyPin|EnemyLine|OurPin
                        : Consult;
                }
        }
    };
    static bool loses(const Position& p,const Context& ctx,Move m,int defenders) {
        static constexpr Verdicts table{};
        auto a=m.from_sq(),b=m.to_sq();
        auto us=p.side_to_move();
        int flags=Consult+int(bool(p.pinners(us)))*EnemyPin+int(bool(ctx.through[b]&7))*OurLine
                  +int(bool(ctx.through[b]&56)&bool(ctx.all[1]&a))*EnemyLine
                  +int(bool(p.pinners(~us)))*OurPin;
        int code=table.at[type_of(p.piece_on(a))][type_of(p.piece_on(b))]
                       [std::countr_zero(64u|ctx.direct[1][b])][std::countr_zero(64u|unsigned(defenders))];
        return (flags&code) ? !p.see_ge(m) : code>=Loss;
    }

    struct Features {
        int from,to,leave,land,ray,kind,unusual;
#if POLICY_DETAIL
        int delta;
#endif
    };

    struct Targets {
#if POLICY_DETAIL == 2
        Bitboard hit[7]{};
        explicit Targets(const Position& p) {
            const auto them=~p.side_to_move();
            auto big=p.pieces(them,ROOK,QUEEN);
            hit[PAWN]=them==WHITE ? pawn_attacks_bb<WHITE>(big) : pawn_attacks_bb<BLACK>(big);
            for(;big;) {
                const Square q=pop_lsb(big);
                const auto [b,r]=both_attacks_bb(q,p.pieces());
                hit[BISHOP]|=b;
                hit[ROOK]|=r;
                hit[KNIGHT]|=attacks_bb(KNIGHT,q);
                hit[KING]|=attacks_bb(KING,q);
            }
            hit[QUEEN]=hit[BISHOP]|hit[ROOK];
        }
#else
        explicit Targets(const Position&) {}
#endif
    };

    template<bool Normal> static inline Features features(const Position& p,const Context& ctx,Move m,[[maybe_unused]] const Targets& targets) {
        const auto us=p.side_to_move();
        const int flip=56*us;
        const Square a=m.from_sq(),b=m.to_sq();
        const bool castle=!Normal && m.type_of()==CASTLING;
        const auto to=castle ? relative_square(us,b>a?SQ_G1:SQ_C1) : b;
        const auto moved=type_of(p.piece_on(a));
        const auto next=!Normal && m.type_of()==PROMOTION?m.promotion_type():moved;
        const int capture=castle?0:!Normal && m.type_of()==EN_PASSANT?int(PAWN):int(type_of(p.piece_on(b)));
        const int before=(moved-1)*64, after=(next-1)*64;
        Features f;
        f.from=before+(int(a)^flip);
        f.to=after+(int(to)^flip);
        f.leave=ctx.direct[0][a]+64*ctx.direct[1][a];
        // Remove the moving piece from the destination's support. Preserve
        // a second attacker of its kind. Line information remains separate.
        int usTo=ctx.direct[0][to];
        usTo&=~(int(bool(ctx.moves[a]&~ctx.twice[0][moved-1]&to))<<(moved-1));
        f.land=usTo+64*ctx.direct[1][to];
        f.ray=ctx.through[to];
        const bool check=Normal && !(p.blockers_for_king(~us)&a)
                        ? bool(p.check_squares(moved)&b) : p.gives_check(m);
        f.kind=((next-1)*7+capture)*4+2*check+(Normal && loses(p,ctx,m,usTo));
        f.unusual=-1;
        if constexpr (!Normal) {
            const int type=castle?int(b<a):m.type_of()==EN_PASSANT?2:3+next-KNIGHT;
            f.unusual=type*64+(int(b)^flip);
        }
#if POLICY_DETAIL == 2
        // Reverse attacks on heavy pieces, before the move. Evaluate
        // every target together and reuse the map across the legal list.
        int flags=bool(targets.hit[next]&to)+2*bool(targets.hit[moved]&a)
                 +4*bool(ctx.through[a])+8*bool(ctx.moves[a]&ctx.all[1]&p.pieces(us));
        f.delta=(next-1)*16+flags;
#elif POLICY_DETAIL == 1
        Bitboard occ=p.pieces()^a;
        if (!Normal && m.type_of()==EN_PASSANT) occ^=square_bb(make_square(file_of(b),rank_of(a)));
        Bitboard reach;
        if (castle) {
            const auto rook=relative_square(us,b>a?SQ_F1:SQ_D1);
            occ=(occ^b)|to|rook;
            reach=attacks_bb(KING,to)|attacks_bb(ROOK,rook,occ);
        } else reach=next==PAWN ? attacks_bb(PAWN,to,us) : attacks_bb(next,to,occ);
        auto old=ctx.moves[a];
        auto left=square_bb(a), landed=square_bb(to), enemy=p.pieces(~us);
        if constexpr (!Normal) {
            if (castle) {
                old|=ctx.moves[b];
                left|=square_bb(b);
                landed|=square_bb(relative_square(us,b>a?SQ_F1:SQ_D1));
            } else if (m.type_of()==EN_PASSANT)
                enemy^=square_bb(make_square(file_of(b),rank_of(a)));
        }
        const auto gain=reach&~old, drop=old&~reach&~landed;
        const auto heavy=p.pieces(~us,ROOK,QUEEN);
        const auto minor=p.pieces(~us,KNIGHT,BISHOP);
        const auto trouble=p.pieces(us)&ctx.all[1]&~left;
        const int changes=bool(gain&heavy) + 2*bool(gain&minor)
                         + 4*bool(gain&enemy&~ctx.all[1]) + 8*bool(gain&trouble)
                         +16*bool(drop&(heavy|minor)) +32*bool(drop&trouble)
                         +64*bool(gain&attacks_bb(KING,p.square<KING>(~us)))
                         +128*bool(ctx.through[a]);
        f.delta=(next-1)*256+changes;
#endif
        return f;
    }

    int score(const Signal& q,const Features& f) const {
        // With <=8 signed rows in [-10,10] plus [0,31], the lane sum
        // fits in a signed byte even on promotions and Chess960 castles.
#if TRIAL_SIMD
        auto z=read32(q.x);
        auto add=[&](const Row& x){ z=_mm256_add_epi8(z,read32(x.w)); };
#else
        int z[Width];
        std::copy_n(q.x,Width,z);
        auto add=[&](const Row& x){for (int j=0;j<Width;++j) z[j]+=x.w[j];};
#endif
        add(origin[f.from]); add(destination[f.to]);
        add(leaving[f.leave]); add(arriving[f.land]);
        add(lines[f.ray]); add(event[f.kind]);
        if (f.unusual>=0) add(special[f.unusual]);
#if POLICY_DETAIL
        add(changes[f.delta]);
#endif
#if TRIAL_SIMD
        const auto pos=_mm256_max_epi8(z,_mm256_setzero_si256());
        return reduce(_mm256_madd_epi16(_mm256_maddubs_epi16(pos,read32(out.w)),_mm256_set1_epi16(1)));
#else
        int result=0;
        for(int i=0;i<Width;++i) result+=std::max(0,z[i])*out.w[i];
        return result;
#endif
    }
    void logits(const Position& p,const Context& ctx,const Move* moves,int n,int* output) const {
        const Targets targets(p);
        Signal query;
        board.forward<false,8>(ctx.h,query.x);
        for(auto& x:query.x) x=std::min<u8>(31,x);
        for(int i=0;i<n;++i) {
            const Move m=moves[i];
            output[i]=m.type_of()==NORMAL ? score(query,features<true>(p,ctx,m,targets))
                                          : score(query,features<false>(p,ctx,m,targets));
        }
    }
};
} // namespace trial
