// SPDX-License-Identifier: GPL-3.0-or-later
// Four specialists, one incremental state. All inputs are current-board facts.
#pragma once
#include "kernel.h"
#include "placement.h"
#include "experts.h"
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <memory>

namespace astra63 {
using namespace Stockfish;
using Net::Board;
using State = crossed::SmallState;
using Base = crossed::Model::Output;
using u16 = uint16_t;
inline void check(bool ok, const char* message) {
    if (!ok) { fprintf(stderr,"%s\n",message); std::exit(1); }
}
template<class T> void load(const char* path,T& obj,const char* magic) {
    FILE* f=std::fopen(path,"rb");
    check(f && fread(&obj,sizeof(T),1,f)==1 && getc(f)==EOF && !ferror(f)
          && !memcmp(&obj,magic,8),"invalid network");
    fclose(f);
}
inline void loadSeed(const char* path,crossed::PieceCore& core) {
    auto old=std::make_unique<crossed::Folded>();
    load(path,*old,"CROSS63a");
    crossed::expand(*old,core);
}
enum Mode { Structure, Pressure, Contacts, Race };
enum Link { Split, Coupled };
struct Config { int mode,link; };
constexpr int Channels=32, Inputs=24, Keys=2*5*6*7;
inline crossed::PieceContext context(const Board& b) {
    return {b.stm,{lsb(b.by[0][KING]),lsb(b.by[1][KING])},popcount(b.occ),b.fifty()};
}
template<int Sign> inline void change(const crossed::PieceCore& model,State& s,int c,int t,Bitboard bits) {
    while (bits) model.change<Sign>(s,c,t-1,pop_lsb(bits));
}
inline void refresh(const crossed::PieceCore& model,State& s,const Board& b) {
    s={};
    for (int c:{0,1}) for (int t=PAWN;t<=KING;++t) change<1>(model,s,c,t,b.by[c][t]);
}
inline void update(const crossed::PieceCore& model,State& s,const State& parent,const Board& a,const Board& b) {
    s=parent;
    for (int c:{0,1}) for (int t=PAWN;t<=KING;++t) {
        Bitboard before=a.by[c][t],after=b.by[c][t];
        if (before!=after) {
            change<-1>(model,s,c,t,before&~after);
            change<1>(model,s,c,t,after&~before);
        }
    }
}
inline Bitboard fill(Bitboard x, int c) {
    if (c==WHITE) { x|=x<<8; x|=x<<16; x|=x<<32; }
    else { x|=x>>8; x|=x>>16; x|=x>>32; }
    return x;
}
struct Facts {
    // At most one key per attacked non-king, including geometric defenders.
    u16 key[62]; // 30 victims, 30 passers (conservative record bound), two endgame keys
    int n;
    float x[Inputs];
    Bitboard passed;
    void extract(const Board& b,int mode,int diff,Facts* detailed=nullptr,const Experts::Sight* sight=nullptr) {
        const int u=b.stm,v=u^1;
        const auto both=[&](int t) {return b.by[u][t]|b.by[v][t];};
        const auto pawns=both(PAWN), bishops=both(BISHOP);
        constexpr Bitboard Dark=0xaa55aa55aa55aa55ULL, Left=0x0f0f0f0f0f0f0f0fULL;
        const auto wp=b.by[WHITE][PAWN],bp=b.by[BLACK][PAWN];
        auto passedW=wp&~fill((bp>>8)|pawn_attacks_bb<BLACK>(bp),BLACK);
        auto passedB=bp&~fill((wp<<8)|pawn_attacks_bb<WHITE>(wp),WHITE);
        passed=passedW|passedB;
        auto us=u==WHITE?passedW:passedB,them=u==WHITE?passedB:passedW;
        x[0]=1.f;
        x[1]=.5f*diff;
        x[2]=.5f*std::abs(diff);
        x[3]=.5f*(popcount(b.by[u][PAWN])-popcount(b.by[v][PAWN]));
        x[4]=popcount(pawns)*.125f;
        x[5]=popcount(both(KNIGHT)|bishops)*.25f;
        x[6]=popcount(both(ROOK))*.5f;
        x[7]=popcount(both(QUEEN))*.5f;
        x[8]=b.fifty()/32.f;
        x[9]=popcount(b.by[u][BISHOP])==1 && popcount(b.by[v][BISHOP])==1 && popcount(bishops&Dark)==1;
        x[10]=!(pawns&Left)||!(pawns&~Left);
        x[11]=popcount(wp<<8&bp)*.5f;
        x[12]=popcount(us)*.5f;
        x[13]=popcount(them)*.5f;
        n=0;
        if (mode==Structure) { std::fill(x+14,x+21,0.f); return; }
        Bitboard att[2][7],all[2];
        for (int c:{0,1}) {
            if (sight) std::copy_n(sight->by[c],7,att[c]); else b.attacks(c,att[c]);
            const auto& a=att[c];
            all[c]=a[1]|a[2]|a[3]|a[4]|a[5]|a[6];
        }
        // A three-bit min by piece kind at every square in parallel.
        // Bit 0 selects a pawn, bishop or queen, bit 1 a minor or king.
        Bitboard code[2][3];
        for (int c:{0,1}) {
            const auto& a=att[c];
            code[c][0]=a[1] | (~a[2] & (a[3] | (~a[4]&a[5])));
            code[c][1]=~a[1] & (a[2] | a[3] | (a[6]&~(a[4]|a[5])));
            code[c][2]=~(a[1]|a[2]|a[3]) & (a[4]|a[5]|a[6]);
        }
        auto least=[&](int c,Square sq) {
            return int((code[c][0]>>sq&1) | (code[c][1]>>sq&1)*2 | (code[c][2]>>sq&1)*4);
        };
        auto mobility=[&](int c) { return popcount(all[c]&~b.all(c)&~att[1-c][PAWN]); };
        x[14]=(mobility(u)-mobility(v))*.125f;
        x[15]=popcount(att[v][KING]&all[u])*.5f;
        x[16]=popcount(att[u][KING]&all[v])*.5f;
        x[17]=bool(b.by[u][KING]&all[v]);
        int gain[2]{},count=0;
        constexpr int cost[]={0,1,3,3,5,9,12};
        for (int c:{v,u}) for (int t=PAWN;t<=QUEEN;++t)
            for (auto bits=b.by[c][t]&all[1-c];bits;) {
                Square sq=pop_lsb(bits);
                int a=least(1-c,sq), d=least(c,sq);
                // A one-recapture estimate, not legal static exchange evaluation.
                gain[1-c]=std::max(gain[1-c],cost[t]-(d?cost[a]:0));
                auto raw=u16((((c==u)*5+t-1)*6+a-1)*7+d);
                if (mode==Contacts) key[n++]=raw;
                if (detailed) detailed->key[count]=raw;
                if (mode==Race) {
                    // N and B have the same exchange value. Share their attacker
                    // and defender buckets, giving 120 rows back to the endgame.
                    int aa=a-(a>=BISHOP),dd=d-(d>=BISHOP);
                    key[n++]=u16((((c==u)*5+t-1)*5+aa-1)*6+dd);
                }
                ++count;
            }
        if (mode==Race) {
            for (int c:{u,v}) {
                int side=c!=u;
                int king=lsb(b.by[1-c][KING]);
                for (auto bits=c==u?us:them;bits;) {
                    int sq=pop_lsb(bits),rank=(sq^(56*c))/8;
                    int stop=sq+(c==WHITE?8:-8);
                    int left=std::min(5,7-rank); // approximate first double step
                    int distance=std::max(std::abs(king%8-sq%8),7-(king^(56*c))/8);
                    bool late=distance>left+side;
                    bool backed=bool(all[c]&Square(stop));
                    bool held=bool((b.occ|all[1-c])&Square(stop));
                    key[n++]=u16(300+(side*6+rank-1)*8+late*4+backed*2+held);
                }
                int force=std::min(2,popcount(b.by[c][KNIGHT]|b.by[c][BISHOP])
                    +2*int(bool(b.by[c][ROOK]|b.by[c][QUEEN])));
                int pawns=std::min(3,popcount(b.by[c][PAWN]));
                key[n++]=u16(396+(side*3+force)*4+pawns);
            }
        }
        x[18]=gain[u]*.5f;
        x[19]=gain[v]*.5f;
        x[20]=count*.25f;
        if (detailed) {
            detailed->n=count;
            detailed->passed=passed;
            std::copy_n(x,21,detailed->x);
        }
    }
    void condition(Base z) {x[21]=z.a*.5f; x[22]=z.d*.5f; x[23]=std::abs(x[21]);}
};
struct Output {
    // a = half the conditional winner log odds. Second output is g (split)
    // or the middle logit d (coupled). No log/exp round trip in search.
    float a,second;
    Base logits(int link) const {
        return {a,link==Split ? second+std::abs(a)+std::log1p(std::exp(-2*std::abs(a))) : second};
    }
    struct WDL {float win,draw,loss;};
    WDL wdl(int link) const {
        if (link==Split) {
            float q=1/(1+std::exp(-2*a)), decisive=1/(1+std::exp(second));
            return {decisive*q,1-decisive,decisive*(1-q)};
        }
        float top=std::max(std::abs(a),second);
        float w=std::exp(a-top),d=std::exp(second-top),l=std::exp(-a-top),z=w+d+l;
        return {w/z,d/z,l/z};
    }
};
constexpr float EdgeScale=1.f/128;
struct Hidden {alignas(32) float h[Channels]; float s;};
template<class T> struct Heads {
    T edge[Keys][Channels];
    float weight[Inputs][Channels],out[2][Channels],anchor[4],bias[2];
    void affine(const Facts& f,Hidden& z) const {
        const auto& x=f.x;
        auto& h=z.h;
#if defined(__AVX2__)
        if constexpr(sizeof(T)==1) {
            static_assert(Channels==32);
            __m256i sums[2]{};
            for (int i=0;i<f.n;++i) {
                auto& row=edge[f.key[i]];
                for (int p:{0,1}) {
                    auto b=_mm_loadu_si128(reinterpret_cast<const __m128i*>(row+16*p));
                    sums[p]=_mm256_add_epi16(sums[p],_mm256_cvtepi8_epi16(b));
                }
            }
            __m256 y[4];
            for (int p:{0,1}) {
                auto expand=[](__m128i a) {
                    return _mm256_mul_ps(_mm256_set1_ps(EdgeScale),
                            _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(a)));
                };
                y[p*2]=expand(_mm256_castsi256_si128(sums[p]));
                y[p*2+1]=expand(_mm256_extracti128_si256(sums[p],1));
            }
            for (int i=0;i<Inputs;++i) {
                auto v=_mm256_set1_ps(x[i]);
                for (int p=0;p<4;++p)
                    y[p]=_mm256_add_ps(y[p],_mm256_mul_ps(_mm256_loadu_ps(weight[i]+8*p),v));
            }
            for (int p=0;p<4;++p) _mm256_store_ps(h+8*p,y[p]);
        } else
#endif
        {
            std::fill_n(h,Channels,0.f);
            for (int i=0;i<f.n;++i) {
                const auto& row=edge[f.key[i]];
                for (int j=0;j<Channels;++j) h[j]+=float(row[j]);
            }
            if constexpr(sizeof(T)==1) for (float& y:h) y*=EdgeScale;
            for (int i=0;i<Inputs;++i)
                for (int j=0;j<Channels;++j) h[j]+=x[i]*weight[i][j];
        }
    }
    Output readout(const Facts& f,int link,Hidden& z) const {
        const auto& x=f.x;
        const auto& h=z.h;
        const float s=z.s=anchor[0]*x[1]+anchor[1]*x[18]+anchor[2]*x[19]+anchor[3]*x[21];
        float a=bias[0]+s,d=bias[1]-(link==Split?std::abs(s):0.f);
        for (int j=0;j<Channels;++j) {
            float v=std::clamp(h[j],0.f,1.f);
            a+=out[0][j]*v*v;
            d+=out[1][j]*v*v;
        }
        return {a,d};
    }
    Output eval(const Facts& f,int link,Hidden& z) const {
        affine(f,z);
        return readout(f,link,z);
    }
};
struct LegacyNetwork {
    char magic[8];
    Config cfg;
    crossed::Folded core;
    Heads<int8_t> head;
};
static_assert(sizeof(LegacyNetwork)==124480);
struct Network {
    char magic[8]={'C','R','S','T','A','C','K','2'};
    Config cfg;
    crossed::PieceCore core;
    Heads<int8_t> head;
    Output eval(const Board& b,const State& s) const {
        auto z=project(core,s,context(b));
        Facts f;
        f.extract(b,cfg.mode,(s.material[b.stm]-s.material[1-b.stm])/2);
        f.condition(z);
        Hidden hidden;
        return head.eval(f,cfg.link,hidden);
    }
    bool valid() const {
        if (memcmp(magic,"CRSTACK2",8) || memcmp(core.magic,"CROSS63b",8) ||
            (cfg.link!=Split && cfg.link!=Coupled) || cfg.mode<Structure || cfg.mode>Race)
            return false;
        for (auto& pair:core.material) for (int m:pair) if (std::abs(m)>4096) return false;
        for (float v:core.scale) if (v!=1.f/(127*127*128)) return false;
        auto sane=[](auto& row) {
            for (float x:row) if (!(std::abs(x)<=4)) return false;
            return true;
        };
        for (auto& row:head.weight) if (!sane(row)) return false;
        for (auto& row:head.out) if (!sane(row)) return false;
        return sane(head.anchor) && sane(head.bias);
    }
    bool decode(const uint8_t* src,size_t size) {
        if (size==sizeof(Network)) {
            std::memcpy(this,src,size);
        } else if (size==sizeof(LegacyNetwork)) {
            auto old=std::make_unique<LegacyNetwork>();
            std::memcpy(old.get(),src,size);
            if (memcmp(old->magic,"CRSTACK1",8) || memcmp(old->core.magic,"CROSS63a",8)) return false;
            std::memcpy(magic,"CRSTACK2",8);
            cfg=old->cfg;
            crossed::expand(old->core,core);
            head=old->head;
        } else return false;
        return valid();
    }
    // Return the disk version so the trainer can require a matching optimizer.
    int read(const char* name) {
        FILE* file=std::fopen(name,"rb");
        check(file,"cannot open network");
        auto data=std::make_unique<uint8_t[]>(sizeof(Network));
        size_t size=fread(data.get(),1,sizeof(Network),file);
        check(getc(file)==EOF && !ferror(file) && !fclose(file) && decode(data.get(),size),
              "unsupported or invalid stack");
        return size==sizeof(Network)?2:1;
    }
};
// Decode into a fresh object. Callers only install it after both experts pass.
inline bool decodePair(const uint8_t* src,size_t size,Network& contact,Network& race) {
    if (size!=2*sizeof(Network) && size!=2*sizeof(LegacyNetwork)) return false;
    const size_t n=size/2;
    return contact.decode(src,n) && race.decode(src+n,n) &&
           contact.cfg.mode==Contacts && race.cfg.mode==Race &&
           contact.cfg.link==Split && race.cfg.link==Split;
}
// Combine two independently trained split networks. The pair scans each
// changed bitboard, each attack map and each attacked victim once.
struct PairState { State s[2]; Experts::KingSums king; };
using Placement = PlacementWeights<Channels>;
struct Pair {
    const Network& full;
    const Network& race;
    const Placement* placement=nullptr;
    const Experts* experts=nullptr;
    void verify() const {
        check(full.cfg.mode==Contacts && race.cfg.mode==Race &&
              full.cfg.link==Split && race.cfg.link==Split,"need split contacts and split race");
    }
    void rebuild(PairState& s,const Board& b) const {
        refresh(full.core,s.s[0],b);
        refresh(race.core,s.s[1],b);
        if (experts) for (int c:{0,1}) experts->rebuild(s.king[c],b,c);
    }
    void advance(PairState& dst,const PairState& parent,const Board& a,const Board& b) const {
        dst=parent;
        if (experts) experts->advance(dst.king,a,b);
        for (int c:{0,1}) for (int t=PAWN;t<=KING;++t) {
            Bitboard before=a.by[c][t],after=b.by[c][t];
            if (before!=after) {
                for (auto off=before&~after;off;) {
                    int sq=pop_lsb(off);
                    full.core.change<-1>(dst.s[0],c,t-1,sq);
                    race.core.change<-1>(dst.s[1],c,t-1,sq);
                }
                for (auto on=after&~before;on;) {
                    int sq=pop_lsb(on);
                    full.core.change<1>(dst.s[0],c,t-1,sq);
                    race.core.change<1>(dst.s[1],c,t-1,sq);
                }
            }
        }
    }
    static Output combine(Output f,Output r) {
        return {.5f*(f.a+r.a),.5f*(f.second+r.second)};
    }
    Output finish(const Board& b,int row,Output contact,const Facts& r) const {
        Hidden h;
        race.head.affine(r,h);
        if (placement)
            placement->add(b,r.passed,r.x,row,contact.a,h.h);
        return combine(contact,race.head.readout(r,Split,h));
    }
    Output eval(const Board& b,const PairState& state,Facts& r) const {
        Facts f;
        const auto& s=state.s[0];
        const int diff=(s.material[b.stm]-s.material[1-b.stm])/2;
        auto ctx=context(b);
        if (experts) {
            const Experts::Sight sight(b);  // every attack once, for the facts and the experts
            r.extract(b,Race,diff,&f,&sight);
            float g[2][4],more[2][Channels];
            f.condition(project(full.core,s,ctx,g[0]));
            r.condition(project(race.core,state.s[1],ctx,g[1]));
            experts->eval(b,state.king,more,sight);
            Output y[2];
            for (int e:{0,1}) {
                Hidden h;
                const auto& head=e?race.head:full.head;
                const Facts& facts=e?r:f;
                head.affine(facts,h);
                for (int j=0;j<Channels;++j) h.h[j]+=more[e][j];
                for (int i=0;i<4;++i) for (int j=0;j<Channels;++j) h.h[j]+=.5f*g[e][i]*experts->group[e][i][j];
                y[e]=head.readout(facts,Split,h);
            }
            return combine(y[0],y[1]);
        }
        r.extract(b,Race,diff,&f);
        f.condition(project(full.core,s,ctx));
        r.condition(project(race.core,state.s[1],ctx));
        Hidden h;
        return finish(b,ctx.row(),full.head.eval(f,Split,h),r);
    }
    Output eval(const Board& b,const PairState& state) const {
        Facts r;
        return eval(b,state,r);
    }
    // Independent attack scans for the worker and record scorer's check mode.
    Output unfused(const Board& b,const PairState& state) const {
        const auto& s=state.s[1];
        auto ctx=context(b);
        Facts r;
        r.extract(b,Race,(s.material[b.stm]-s.material[1-b.stm])/2);
        r.condition(project(race.core,s,ctx));
        return finish(b,ctx.row(),full.eval(b,state.s[0]),r);
    }
};
static_assert(sizeof(Network)==142880 && sizeof(PairState)==1800+sizeof(Experts::KingSums));

// Decode a complete generation into fresh storage before publishing it.
// Both embedded bytes and external files use this exact same decoder.
struct PairWeights {
    Network contact,race;
    Placement placement;
    alignas(64) uint8_t lead[56];  // puts every row of the experts in one cache line
    Experts experts;  // in use when its magic is set
    static_assert((56 + offsetof(Experts,row)) % 64 == 0 && (56 + offsetof(Experts,king)) % 64 == 0);

    static constexpr size_t HeaderBytes = 8 + sizeof(uint32_t);
    static constexpr size_t BaseBytes = 2 * sizeof(Network);
    static constexpr size_t PlacementBytes = HeaderBytes + BaseBytes + sizeof(Placement::columns);
    static constexpr size_t CountBytes = PlacementBytes + sizeof(Placement::response);
    static constexpr size_t MaxBytes = BaseBytes + sizeof(Experts);
    static_assert(PlacementBytes == 286796 && CountBytes == 286889 && MaxBytes > CountBytes);

    Pair pair() const {
        return {contact,race,placement.flags ? &placement : nullptr,experts.magic[0] ? &experts : nullptr};
    }
    bool decode(const uint8_t* src,size_t size) {
        experts.magic[0]=0;
        if (size == MaxBytes) {
            placement.flags = 0;
            std::memcpy(&experts,src+BaseBytes,sizeof experts);
            if (experts.valid() && decodePair(src,BaseBytes,contact,race)) return true;
            experts.magic[0]=0;
            return false;
        }
        if (size == BaseBytes || size == 2 * sizeof(LegacyNetwork)) {
            placement.flags = 0;
            return decodePair(src,size,contact,race);
        }
        if ((size != PlacementBytes && size != CountBytes) || std::memcmp(src,"CRPLACE1",8))
            return false;
        uint32_t flags;
        std::memcpy(&flags,src+8,sizeof flags);
        if (!Placement::validFlags(flags) || bool(flags & Placement::ByCount) != (size == CountBytes))
            return false;
        if (!decodePair(src+HeaderBytes,BaseBytes,contact,race))
            return false;
        std::memcpy(placement.columns,src+HeaderBytes+BaseBytes,sizeof placement.columns);
        if (flags & Placement::ByCount)
            std::memcpy(placement.response,src+PlacementBytes,sizeof placement.response);
        placement.flags = flags;
        return true;
    }
    bool load(const char* path) {
        FILE* file=std::fopen(path,"rb");
        if (!file) return false;
        auto data=std::make_unique<uint8_t[]>(MaxBytes+1);
        const size_t size=std::fread(data.get(),1,MaxBytes+1,file);
        const bool ok=std::feof(file) && !std::ferror(file);
        return std::fclose(file)==0 && ok && decode(data.get(),size);
    }
};
} // namespace astra63
