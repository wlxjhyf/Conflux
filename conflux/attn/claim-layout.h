#pragma once
#include <algorithm>
#include <cstdlib>

struct conflux_claim_layout {
    int pages,groups,strip;

    conflux_claim_layout(int length,int groups,int queries):pages((length+63)/64),groups(groups),strip(1) {
        if (queries>1) if (const char * s=std::getenv("CONFLUX_ATTN_PAGE_GROUP")) {
            int n=std::atoi(s);
            if(n==2 || n==4 || n==8 || n==16) strip=n;
        }
    }
    int contiguous_pages(int rank) const {
        if(rank==pages*groups) return pages;
        int base=rank/(strip*groups)*strip, n=std::min(strip,pages-base);
        return base+std::max(0,rank-base*groups-(groups-1)*n);
    }

    template<class Visitor>
    void visit(int lo,int hi,Visitor fn) const {
        while(lo<hi) {
            int base=lo/(strip*groups)*strip, n=std::min(strip,pages-base);
            int offset=lo-base*groups, g=offset/n, p=offset%n;
            if(!offset && hi-lo>=n*groups) {
                int stop=hi==pages*groups?pages:hi/(strip*groups)*strip;
                fn(base,stop,0,groups);
                lo=stop*groups;
            } else if(!p && hi-lo>=n) {
                int ng=std::min(groups-g,(hi-lo)/n);
                fn(base,base+n,g,ng);
                lo+=n*ng;
            } else {
                int np=std::min(n-p,hi-lo);
                fn(base+p,base+p+np,g,1);
                lo+=np;
            }
        }
    }
};
