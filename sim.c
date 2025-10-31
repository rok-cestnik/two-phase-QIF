// Compile: gcc -O3 -std=c11 -lm -o sim sim.c

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <complex.h>
#include <string.h>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#ifdef _WIN32
  #include <direct.h>
  #define mkdir_p(dir) _mkdir(dir)
#else
  #include <sys/stat.h>
  #include <sys/types.h>
  #define mkdir_p(dir) mkdir((dir), 0755)
#endif

// ------------------------------
// Parameters
// ------------------------------
static const int    N        = 1000000;
static const double vmin     = -3.0;
static const double vmax     = 13.0;
static const double I0       = -0.2;
static const double Delta    = 0.05;
static const double J_gain   = 3.0;
static const double g_gain   = 0.05;
static const int    T        = 300000;
static const double dt       = 0.0001;
static const int    sampling = 40;
static const int    SAVE_STEPS = (T/sampling);
static const int    SNAPS    = 100;

// RNG: Box-Muller standard normal
static inline double urand(void) {
    return (rand() + 1.0) / ((double)RAND_MAX + 2.0); // uniform in (0,1)
}
static double randn(void) {
    double u1 = urand();
    double u2 = urand();
    return sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
}

// ------------------------------
// Deterministic Cauchy sample vector
// ------------------------------
static void cauchy_det(double *eta, int n, double eps) {
    for (int i = 0; i < n; ++i) {
        double k = (double)(i + 1);
        double u = eps + (k - 0.5) / n * (1.0 - 2.0 * eps);
        eta[i] = tan(M_PI * (u - 0.5));
    }
}

// ------------------------------
// Utility: transition maps v1<->v2
// ------------------------------
static inline double v2_from_v1(double v1) {
    return -vmin * vmax / v1 + (vmin + vmax);
}
static inline double v1_from_v2(double v2) {
    return vmin * vmax / (vmin + vmax - v2);
}
static inline double v_trans(double v, int p) {
    return (p == 0) ? v2_from_v1(v) : v1_from_v2(v);
}

// ------------------------------
// Macro functions on Q (complex)
// ------------------------------
static double R_from_Q(double complex Q, double complex f) {
    // R = ( Im(Q)*|vmax - Q|^2 + Im((vmax - conj(Q)) * f) ) / ( pi*|vmax-Q|^2 - J*Im(Q) )
    double complex diff = (vmax - Q);
    double num = cimag(Q) * pow(cabs(diff), 2.0) + cimag((vmax - conj(Q)) * f);
    double den = M_PI * pow(cabs(diff), 2.0) - J_gain * cimag(Q);
    return num / den;
}
static double V_part(double complex Q) {
    double A = (vmin - creal(Q)) / cimag(Q);
    double B = (vmax - creal(Q)) / cimag(Q);
    double term1 = creal(Q) / M_PI * (atan(B) - atan(A));
    double term2 = cimag(Q) / (2.0 * M_PI) * log((1.0 + B*B) / (1.0 + A*A));
    return term1 + term2;
}
static double V_from_Q(double complex Q) {
    double complex W = conj(-vmin * vmax / Q + (vmin + vmax));
    return V_part(Q) + V_part(W);
}
static void RV_from_Q(double complex Q, double *R_out, double *V_out) {
    double V = V_from_Q(Q);
    double a = 1.0;
    double b = -g_gain;
    double complex c = I0 + g_gain * V + I * Delta;
    double complex f = a*Q*Q + b*Q + c;
    double R = R_from_Q(Q, f);
    *R_out = R;
    *V_out = V;
}
static double complex dQ(double complex Q) {
    double V = V_from_Q(Q);
    double a = 1.0;
    double b = -g_gain;
    double complex c = I0 + g_gain * V + I * Delta;
    double complex f = a*Q*Q + b*Q + c;
    double R = R_from_Q(Q, f);
    return f + J_gain * R;
}
static inline double complex integrate_macro_RK4(double complex Q) {
    double complex k1 = dQ(Q);
    double complex k2 = dQ(Q + 0.5*dt*k1);
    double complex k3 = dQ(Q + 0.5*dt*k2);
    double complex k4 = dQ(Q + dt*k3);
    return Q + (k1 + 2.0*k2 + 2.0*k3 + k4) * (dt / 6.0);
}

// ------------------------------
// Micro dynamics
// ------------------------------
static double dv(int p, double v, double eta, double R, double V) {
    double a = 1.0;
    double b = -g_gain;
    double c = I0 + J_gain * R + g_gain * V + Delta * eta;

    if (p == 0) {
        return a*v*v + b*v + c;
    } else {
        double A = (c / (vmin*vmax)) * v*v;
        double B = (-b - c * 2.0*(vmin+vmax)/(vmin*vmax)) * v;
        double C = (a*vmin*vmax + b*(vmin+vmax) + c * (vmin+vmax)*(vmin+vmax)/(vmin*vmax));
        return A + B + C;
    }
}

// RK4 with global dt
static inline void integrate_RK4(int *p, double *v, double eta, double R, double V, bool *kick) {
    double v0 = *v;
    double k1 = dv(*p, v0,                eta, R, V);
    double k2 = dv(*p, v0 + 0.5*dt*k1,    eta, R, V);
    double k3 = dv(*p, v0 + 0.5*dt*k2,    eta, R, V);
    double k4 = dv(*p, v0 + dt*k3,        eta, R, V);
    double v1 = v0 + (k1 + 2.0*k2 + 2.0*k3 + k4) * (dt / 6.0);

    *kick = false;
    if (v1 < vmin || v1 > vmax) {
        if (*p == 0 && v1 > vmax) *kick = true;
        v1 = v_trans(v1, *p);
        *p = (*p + 1) % 2;
    }
    *v = v1;
}

// RK4 with arbitrary step h, used in the midpoint probe
static inline void integrate_RK4_h(int *p, double *v, double h, double eta, double R, double V, bool *kick) {
    double v0 = *v;
    double k1 = dv(*p, v0,              eta, R, V);
    double k2 = dv(*p, v0 + 0.5*h*k1,   eta, R, V);
    double k3 = dv(*p, v0 + 0.5*h*k2,   eta, R, V);
    double k4 = dv(*p, v0 + h*k3,       eta, R, V);
    double v1 = v0 + (k1 + 2.0*k2 + 2.0*k3 + k4) * (h / 6.0);

    *kick = false;
    if (v1 < vmin || v1 > vmax) {
        if (*p == 0 && v1 > vmax) *kick = true;
        v1 = v_trans(v1, *p);
        *p = (*p + 1) % 2;
    }
    *v = v1;
}

// ------------------------------
// Helpers
// ------------------------------
static inline double mean_double(const double *x, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += x[i];
    return s / n;
}
static void ensure_data_dir(void) { mkdir_p("data"); }
static void ensure_states_dir(void) { mkdir_p("data/states"); }

static void save_vector_csv(const char *path, const double *x, int n) {
    FILE *f = fopen(path, "w");
    if (!f) { fprintf(stderr, "Failed to open %s\n", path); return; }
    for (int i = 0; i < n; ++i) fprintf(f, "%.17g\n", x[i]);
    fclose(f);
}
static void save_vector_complex_csv(const char *path, const double complex *x, int n) {
    FILE *f = fopen(path, "w");
    if (!f) { fprintf(stderr, "Failed to open %s\n", path); return; }
    fprintf(f, "real,imag\n");
    for (int i = 0; i < n; ++i) fprintf(f, "%.17g,%.17g\n", creal(x[i]), cimag(x[i]));
    fclose(f);
}
static void save_int_vector_csv(const char *path, const int *x, int n) {
    FILE *f = fopen(path, "w");
    if (!f) { fprintf(stderr, "Failed to open %s\n", path); return; }
    for (int i = 0; i < n; ++i) fprintf(f, "%d\n", x[i]);
    fclose(f);
}
static void save_matrix_csv(const char *path, double **mat, int rows, int cols) {
    FILE *f = fopen(path, "w");
    if (!f) { fprintf(stderr, "Failed to open %s\n", path); return; }
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (c) fputc(',', f);
            fprintf(f, "%.17g", mat[r][c]);
        }
        fputc('\n', f);
    }
    fclose(f);
}

// ------------------------------
// Initial vs, ps from Q
// ------------------------------
static void vs_from_Q(double complex Q, double *vs, int *ps) {
    for (int i = 0; i < N; ++i) {
        double r;
        while (1) {
            double r1 = randn();
            double r2 = randn();
            if (fabs(r2) > 1e-6) { r = r1 / r2; break; }
        }
        double v = creal(Q) + cimag(Q) * r;
        int p = 0;
        if (v > vmax || v < vmin) { v = v2_from_v1(v); p = 1; }
        vs[i] = v; ps[i] = p;
    }
}

// ------------------------------
// Main
// ------------------------------
int main(void) {
	
    srand(12345u); // fixed seed

    ensure_data_dir();
    ensure_states_dir();

    // Initial macro Q
    double complex Q = -0.13041436276129273 + 0.5954177044046015 * I;

    // Micro initial conditions
    double *vs   = (double*)malloc(sizeof(double)*N);
    int    *ps   = (int*)malloc(sizeof(int)*N);
    double *etas = (double*)malloc(sizeof(double)*N);
    if (!vs || !ps || !etas) { fprintf(stderr, "OOM allocating micro arrays\n"); return 1; }

    // Buffers for midpoint probe state
    double *vs_mid = (double*)malloc(sizeof(double)*N);
    int    *ps_mid = (int*)malloc(sizeof(int)*N);
    if (!vs_mid || !ps_mid) { fprintf(stderr, "OOM allocating probe buffers\n"); return 1; }

    vs_from_Q(Q, vs, ps);
    cauchy_det(etas, N, 0.000001); // truncated deterministic Cauchy

    double R = 0.0;
    double V = mean_double(vs, N);

    // Time series storage (downsampled)
    double complex *Qt  = (double complex*)malloc(sizeof(double complex)*SAVE_STEPS);
    double *Rt  = (double*)malloc(sizeof(double)*SAVE_STEPS);
    double *Vt  = (double*)malloc(sizeof(double)*SAVE_STEPS);
    double *RtM = (double*)malloc(sizeof(double)*SAVE_STEPS);
    double *VtM = (double*)malloc(sizeof(double)*SAVE_STEPS);
    if (!Qt || !Rt || !Vt || !RtM || !VtM) { fprintf(stderr, "OOM allocating macro time series\n"); return 1; }

    // WARNING: vst can be huge for large N,T
    const int SERIES = N / 100;
    double **vst = (double**)malloc(sizeof(double*)*SERIES);
    if (!vst) { fprintf(stderr, "OOM allocating vst rows\n"); return 1; }
    for (int r = 0; r < SERIES; ++r) {
        vst[r] = (double*)malloc(sizeof(double)*SAVE_STEPS);
        if (!vst[r]) { fprintf(stderr, "OOM allocating vst row %d\n", r); return 1; }
    }
    int save_idx = 0;

    // Precompute equally spaced snapshot steps
    int shot_steps[SNAPS > 0 ? SNAPS : 1];
    if (SNAPS > 0) {
        if (SNAPS == 1) {
            shot_steps[0] = T - 1;
        } else {
            for (int s = 0; s < SNAPS; ++s) {
                double frac = (double)s / (double)(SNAPS - 1);
                int step = (int) llround(frac * (double)(T - 1));
                if (step < 0) step = 0;
                if (step >= T) step = T - 1;
                shot_steps[s] = step;
            }
        }
    }
    int snapshot_idx = 0;
	
	// Running average of R over the last 'sampling' block
	double R_accum = 0.0;
	int    R_count = 0;
	
    // Main loop
    for (int t = 0; t < T; ++t) {
        if (t % 100 == 0) {
            printf("t = %d/%d\n", t/100, T/100);
            fflush(stdout);
        }

        // -------- Micro: Midpoint RK2 coupling --------
        // PROBE (half-step): from (ps,vs) -> (ps_mid,vs_mid) with (R,V)
        int    kicks_mid = 0;
        double Vsum_mid  = 0.0;
        double h = 0.5 * dt;

        for (int n = 0; n < N; ++n) {
            int    ptmp = ps[n];
            double vtmp = vs[n];
            bool   kick = false;
            integrate_RK4_h(&ptmp, &vtmp, h, etas[n], R, V, &kick);
            if (kick) kicks_mid++;
            Vsum_mid    += vtmp;
            ps_mid[n]    = ptmp;
            vs_mid[n]    = vtmp;
        }
        // Midpoint estimates (average rate over half-step)
        double R_mid = (double)kicks_mid / (N * h);
        double V_mid = Vsum_mid / N;

        // REAL step (full dt): from original (ps,vs) using (R_mid, V_mid)
        int    kicks_real = 0;
        double Vsum_real  = 0.0;
        // accumulate R for average over the sampling block
		R_accum += R;
		R_count += 1;
        for (int n = 0; n < N; ++n) {
            bool kick = false;
            integrate_RK4(&ps[n], &vs[n], etas[n], R_mid, V_mid, &kick);
            if (kick) kicks_real++;
            Vsum_real += vs[n];

            if ((t % sampling) == 0 && (n % 100) == 0) {
                int row = n / 100;
                if (save_idx < SAVE_STEPS) vst[row][save_idx] = vs[n];
            }
        }

        // Commit observables from REAL step
        R = (double)kicks_real / (N * dt);
        V = Vsum_real / N;

        // -------- Macro step --------
        Q = integrate_macro_RK4(Q);

        // -------- Save downsampled --------
        if ((t % sampling) == 0) {
            if (save_idx < SAVE_STEPS) {
				double R_avg = (R_count > 0) ? (R_accum / R_count) : R;
                Rt[save_idx]  = R_avg;
                Vt[save_idx]  = V;
                R_accum = 0.0;
				R_count = 0;
                double Rm, Vm;
                RV_from_Q(Q, &Rm, &Vm);
                Qt[save_idx]  = Q;
                RtM[save_idx] = Rm;
                VtM[save_idx] = Vm;
                save_idx++;
            }
        }

        // -------- Equally spaced full-state snapshots (vs, ps) --------
        if (SNAPS > 0 && snapshot_idx < SNAPS && t == shot_steps[snapshot_idx]) {
            char path_vs[256], path_ps[256];
            snprintf(path_vs, sizeof(path_vs), "data/states/vs%d.csv", snapshot_idx);
            snprintf(path_ps, sizeof(path_ps), "data/states/ps%d.csv", snapshot_idx);
            save_vector_csv(path_vs, vs, N);
            save_int_vector_csv(path_ps, ps, N);
            snapshot_idx++;
        }
    }

    // Write outputs (CSV)
    save_vector_csv("data/Rt.csv",   Rt,  SAVE_STEPS);
    save_vector_csv("data/Vt.csv",   Vt,  SAVE_STEPS);
    save_vector_complex_csv("data/Qt.csv", Qt, SAVE_STEPS);
    save_vector_csv("data/Rt_M.csv", RtM, SAVE_STEPS);
    save_vector_csv("data/Vt_M.csv", VtM, SAVE_STEPS);
    save_matrix_csv("data/vst.csv", vst, SERIES, SAVE_STEPS);

    // Cleanup
    for (int r = 0; r < SERIES; ++r) free(vst[r]);
    free(vst);
    free(vs); free(ps); free(etas);
    free(vs_mid); free(ps_mid);
    free(Qt); free(Rt); free(Vt); free(RtM); free(VtM);

    printf("Done. CSV files written in ./data\n");
    
    return 0;
    
}
