#pragma once
#include <cmath>
#include <cstdint>
#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif

struct Atom {
    int n, up;
    double z[3], beta;
    HD double cusp(int i, int j) const {
        if (beta==0) return 0;
        return (i < up) == (j < up) ? 0.25 : 0.5;
    }
};

struct Random {
    uint64_t s;
    HD explicit Random(uint64_t seed) {
        s = seed + 0x9E3779B97F4A7C15ULL;
        s = (s ^ (s >> 30)) * 0xBF58476D1CE4E5B9ULL;
        s = (s ^ (s >> 27)) * 0x94D049BB133111EBULL;
        s ^= s >> 31;
    }
    HD double next() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return double((s * 0x2545F4914F6CDD1DULL) >> 11) * 0x1p-53;
    }
};

struct Vec {
    double v[3];
    HD double dot(Vec b) const {
        return v[0]*b.v[0] + v[1]*b.v[1] + v[2]*b.v[2];
    }
    HD double norm() const { return sqrt(dot(*this)); }
    HD Vec operator-(Vec b) const {
        return {{v[0]-b.v[0], v[1]-b.v[1], v[2]-b.v[2]}};
    }
};

struct Matrix {
    double a[4][4], inv[4][4];

    // Gauss-Jordan com pivoteamento parcial, como em Python e Fortran.
    HD bool invert(int n) {
        double t[4][8];
        for (int i=0; i<n; ++i)
            for (int j=0; j<n; ++j) {
                t[i][j] = a[i][j];
                t[i][n+j] = i==j;
            }
        for (int c=0; c<n; ++c) {
            int p=c;
            for (int i=c+1; i<n; ++i)
                if (fabs(t[i][c]) > fabs(t[p][c])) p=i;
            double pivot=t[p][c];
            if (pivot==0) return false;
            for (int j=0; j<2*n; ++j) {
                double tmp=t[p][j];
                t[p][j]=t[c][j];
                t[c][j]=tmp/pivot;
            }
            for (int i=0; i<n; ++i) {
                if (i==c) continue;
                double f=t[i][c];
                for (int j=0; j<2*n; ++j) t[i][j]-=f*t[c][j];
            }
        }
        for (int i=0; i<n; ++i)
            for (int j=0; j<n; ++j) inv[i][j]=t[i][n+j];
        return true;
    }
};

HD void orbit(const Atom &a, Vec x, double *row, int n) {
    double r=x.norm();
    row[0]=exp(-a.z[0]*r);
    if (n>1) row[1]=r*exp(-a.z[1]*r);
    if (n>2) {
        double h=exp(-a.z[2]*r);
        for (int j=2; j<n; ++j) row[j]=x.v[j-2]*h;
    }
}

struct Moments {
    double energy, square, kinetic, accepted;
    double o[4], eo[4], oo[4][4];
    HD void count(int, int) {}
};

struct Output : Moments {
    double hist[3][200];
    HD void count(int channel, int bin) { ++hist[channel][bin]; }
};

template<class Result>
HD void measure(const Atom &a, const Vec *x, const Matrix *m, Result &out) {
    double kin=0, pot=0, o[4]={};
    for (int i=0; i<a.n; ++i) {
        int sp=i>=a.up, k=i-sp*a.up, n=sp ? a.n-a.up : a.up;
        double r=x[i].norm();
        pot-=a.n/r;
        if (r<5) out.count(0,int(r/0.025));
        Vec gd={}, gj={};
        double ld=0, lj=0;
        for (int j=0; j<n; ++j) {
            int g=j<2 ? j : 2;
            double z=a.z[g], h=exp(-z*r), c=m[sp].inv[j][k];
            double v=h, dr=-z*h, lap=(z*z-2*z/r)*h;
            if (j==1) {
                v=r*h;
                dr=(1-z*r)*h;
                lap=(z*z*r-4*z+2/r)*h;
            } else if (j>=2) {
                v=x[i].v[j-2]*h;
                dr=-z*v;
                gd.v[j-2]+=h*c;
                lap=v*(z*z-4*z/r);
            }
            for (int l=0; l<3; ++l) gd.v[l]+=dr*x[i].v[l]/r*c;
            ld+=lap*c;
            o[g]-=r*v*c;
        }
        for (int j=0; j<a.n; ++j) {
            if (i==j) continue;
            Vec dx=x[i]-x[j];
            double d=dx.norm(), b=1+a.beta*d, cusp=a.cusp(i,j), u=cusp/(b*b);
            for (int l=0; l<3; ++l) gj.v[l]+=u*dx.v[l]/d;
            lj+=2*u/d-2*u*a.beta/b;
            if (j>i) {
                pot+=1/d;
                o[3]-=u*d*d;
                if (d<8) out.count(cusp==0.25 ? 1 : 2,int(d/0.04));
            }
        }
        kin-=0.5*(ld+lj+gj.dot(gj)+2*gd.dot(gj));
    }
    double e=kin+pot;
    out.energy+=e;
    out.square+=e*e;
    out.kinetic+=kin;
    for (int i=0; i<4; ++i) {
        out.o[i]+=o[i];
        out.eo[i]+=e*o[i];
        for (int j=0; j<4; ++j) out.oo[i][j]+=o[i]*o[j];
    }
}

template<class Result>
HD void walker(Atom a, int steps, int burn, uint64_t seed, Result &out) {
    Random rng(seed);
    Vec x[6];
    Matrix m[2];
    double step[6], hits[6]={};
    out.accepted=-1; // sinaliza matriz singular
    for (int i=0; i<a.n; ++i) {
        step[i]=1;
        for (double &v : x[i].v) v=2*rng.next()-1;
        int sp=i>=a.up;
        orbit(a,x[i],m[sp].a[i-sp*a.up],sp ? a.n-a.up : a.up);
    }
    if (!m[0].invert(a.up) || !m[1].invert(a.n-a.up)) return;
    double accepted=0;
    for (int t=1; t<=steps+burn; ++t) {
        for (int i=0; i<a.n; ++i) {
            int sp=i>=a.up, k=i-sp*a.up, n=sp ? a.n-a.up : a.up;
            Vec trial=x[i];
            for (double &v : trial.v) v+=step[i]*(2*rng.next()-1);
            double row[4], ratio=0, dj=0;
            orbit(a,trial,row,n);
            for (int j=0; j<n; ++j) ratio+=row[j]*m[sp].inv[j][k];
            for (int j=0; j<a.n; ++j) {
                if (i==j) continue;
                double rn=(trial-x[j]).norm(), ro=(x[i]-x[j]).norm();
                dj+=a.cusp(i,j)*(rn/(1+a.beta*rn)-ro/(1+a.beta*ro));
            }
            double u=rng.next();
            if (!ratio || !u || log(u)>=2*(log(fabs(ratio))+dj)) continue;
            x[i]=trial;
            for (int j=0; j<n; ++j) m[sp].a[k][j]=row[j];
            if (!m[sp].invert(n)) return;
            ++hits[i];
            if (t>burn) ++accepted;
        }
        if (t>burn) measure(a,x,m,out);
        else if (t%10==0) {
            for (int i=0; i<a.n; ++i) {
                step[i]*=fmin(2.,fmax(0.5,(hits[i]/10+0.02)/0.5));
                hits[i]=0;
            }
        }
    }
    out.accepted=accepted/(a.n*double(steps));
}
#undef HD
