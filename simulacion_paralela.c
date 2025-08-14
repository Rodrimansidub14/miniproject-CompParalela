/*
  Simulación de tráfico (versión paralela con OpenMP)
  - Paralelismo de datos en luces y vehículos.
  - Paralelismo por tareas en el bucle principal.
  - Ajuste del número de hilos al máximo disponible.
*/

#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <omp.h>

/* ===== Macros de control ===== */
#ifndef ENABLE_TIMING
  #define ENABLE_TIMING 1     // medir tiempos
#endif
#ifndef ENABLE_CHECKS
  // #define ENABLE_CHECKS 1  // valida invariantes por tick
#endif
#ifndef NO_SLEEP
  // #define NO_SLEEP 1
#endif
#ifndef FIXED_SEED
  // #define FIXED_SEED 1234
#endif

/* Chunk por hilo en bucles paralelos de vehículos */
#ifndef OMP_CHUNK
  #define OMP_CHUNK 64
#endif

/* Parada anticipada: criterio y racha requerida */
#ifndef STOP_EPS
  #define STOP_EPS 0          // 0 = parada estricta (sin movimientos)
#endif
#ifndef STOP_STREAK
  #define STOP_STREAK 3       // nº de ticks seguidos cumpliendo el criterio
#endif

#ifdef _WIN32
  #include <windows.h>
  #define SLEEP_1S() Sleep(1000)
#else
  #include <unistd.h>
  #define SLEEP_1S() sleep(1)
#endif

#ifndef SAMPLE_N
  #define SAMPLE_N 20   // cuántos vehículos imprimir como muestra
#endif
#if defined(__GNUC__) || defined(__clang__)
  #define UNUSED_FN __attribute__((unused))
#else
  #define UNUSED_FN
#endif

// ---------------- Parámetros del entorno ----------------
#define MAX_VEHICLES  5000
#define MAX_LIGHTS    16
#define MAX_LANES     4
#define ROAD_LENGTH   500
#define VERBOSE 1

/* ===== Utilidades de tiempo ===== */
static inline double now_sec(void) { return omp_get_wtime(); }
static double ACC_TOTAL = 0.0;  // acumulador de tiempo total

// ---------------- Tipos base del modelo -----------------
typedef enum { LIGHT_RED=0, LIGHT_GREEN=1, LIGHT_YELLOW=2 } LightState;
typedef enum { DIR_NORTH=0, DIR_EAST=1, DIR_SOUTH=2, DIR_WEST=3 } Direction;

static const char* S(LightState s) {
    return (s==LIGHT_RED) ? "ROJO" :
           (s==LIGHT_GREEN) ? "VERDE" : "AMARILLO";
}

// ---------------- Estructuras principales ----------------
typedef struct {
    int           id;
    LightState    state;
    int           pos_lane, pos_cell;
    int           t_in_state;
    int           duration_red, duration_green, duration_yellow;
} TrafficLight;

typedef struct {
    int id, lane, pos, length;
    int speed, max_speed;
    int target_light_id;
    int waiting;
} Vehicle;

typedef struct {
    int           num_lanes, road_length, num_lights, num_vehicles;
    TrafficLight* lights;
    Vehicle*      vehicles;
    int           lane_light_map[MAX_LANES];
} Intersection;

// ---------------- Inicialización ----------------
static void init_intersection(Intersection *inter, int num_vehicles, int num_lights) {
#ifdef FIXED_SEED
    srand((unsigned)FIXED_SEED);
#else
    srand((unsigned)time(NULL));
#endif

    inter->num_lanes    = MAX_LANES;
    inter->road_length  = ROAD_LENGTH;
    inter->num_lights   = num_lights;
    inter->num_vehicles = num_vehicles;

    inter->lights   = (TrafficLight*)malloc(sizeof(TrafficLight)*num_lights);
    inter->vehicles = (Vehicle*)malloc(sizeof(Vehicle)*num_vehicles);

    for (int L = 0; L < MAX_LANES; ++L) inter->lane_light_map[L] = -1;

    // Semáforos
    for (int i = 0; i < num_lights; i++) {
        inter->lights[i].id              = i;
        inter->lights[i].state           = rand()%3;
        inter->lights[i].duration_red    = 3;
        inter->lights[i].duration_green  = 3;
        inter->lights[i].duration_yellow = 1;
        inter->lights[i].t_in_state      = 0;
        inter->lights[i].pos_lane        = i % inter->num_lanes;
        inter->lights[i].pos_cell        = inter->road_length/2;
        inter->lane_light_map[ inter->lights[i].pos_lane ] = i;
    }

    // Vehículos
    for (int i = 0; i < num_vehicles; i++) {
        inter->vehicles[i].id        = i;
        inter->vehicles[i].lane      = i % inter->num_lanes;
        inter->vehicles[i].pos       = rand() % inter->road_length;
        inter->vehicles[i].length    = 1;
        inter->vehicles[i].speed     = 1;
        inter->vehicles[i].max_speed = 2;
        inter->vehicles[i].waiting   = 0;

        int lid = inter->lane_light_map[ inter->vehicles[i].lane ];
        inter->vehicles[i].target_light_id = (lid >= 0 ? lid : 0);
    }
}

// ---------------- Semáforos (for paralelo) ----------------
static inline void step_one_light(TrafficLight *L) {
    L->t_in_state++;
    int limit = (L->state==LIGHT_RED) ? L->duration_red
             : (L->state==LIGHT_GREEN) ? L->duration_green
                                       : L->duration_yellow;
    if (L->t_in_state >= limit) {
        L->t_in_state = 0;
        if      (L->state==LIGHT_RED)   L->state = LIGHT_GREEN;
        else if (L->state==LIGHT_GREEN) L->state = LIGHT_YELLOW;
        else                            L->state = LIGHT_RED;
    }
}

static UNUSED_FN void update_traffic_lights(TrafficLight *lights, int num_lights) {
    #pragma omp parallel for default(none) shared(lights, num_lights)
    for (int i = 0; i < num_lights; i++) step_one_light(&lights[i]);
}

// ---------------- Vehículos (for paralelo) ----------------
// Política B: al alcanzar el final, reaparece en el inicio (respawn).
static UNUSED_FN void move_vehicles(Vehicle *vehicles, int num_vehicles, TrafficLight *lights) {
    #pragma omp parallel for default(none) shared(vehicles, num_vehicles, lights) schedule(static, OMP_CHUNK)
    for (int i = 0; i < num_vehicles; i++) {
        Vehicle *v = &vehicles[i];
        TrafficLight *L = &lights[v->target_light_id];
        int stop_cell = L->pos_cell - v->length;
        int next_pos  = v->pos;

        if (v->lane==L->pos_lane &&
            (L->state==LIGHT_RED || L->state==LIGHT_YELLOW) &&
            v->pos < L->pos_cell && (v->pos + v->speed) >= stop_cell) {
            v->waiting = 1;
            if (stop_cell > v->pos) next_pos = stop_cell;
        } else {
            v->waiting = 0;
            int step = (v->speed > 0 ? v->speed : 1);
            if (step > v->max_speed) step = v->max_speed;

            int np = v->pos + step;
            if (np >= ROAD_LENGTH) {      // respawn
                np = 0;
                v->waiting = 0;
            }
            next_pos = np;
        }
        v->pos = next_pos;
    }
}

/* ===== Validador de estado por tick ===== */
#ifdef ENABLE_CHECKS
static int validate_tick(Vehicle *v, int nv, TrafficLight *L, int nl) {
    int err = 0;
    for (int i = 0; i < nv; i++) {
        if (v[i].pos < 0 || v[i].pos >= ROAD_LENGTH) err++;
        int lid = v[i].target_light_id;
        if (lid < 0 || lid >= nl) { err++; continue; }
        if (v[i].waiting && L[lid].state == LIGHT_GREEN) err++;
    }
    for (int j = 0; j < nl; j++) {
        int lim = (L[j].state == LIGHT_RED) ? L[j].duration_red :
                  (L[j].state == LIGHT_GREEN) ? L[j].duration_green :
                                                L[j].duration_yellow;
        if (L[j].t_in_state < 0 || L[j].t_in_state >= lim) err++;
    }
    return err;
}
#endif

// ---------------- Impresión -------------------------------
static void print_state(int iter, int num_threads,
    Vehicle *vehicles, int nv, TrafficLight *lights, int nl)
{
    (void)num_threads;
#ifdef VERBOSE
    printf("Iteración %d\n", iter);

    // Muestra abreviada de vehículos para evitar flood de logs
    int sample = (nv < SAMPLE_N ? nv : SAMPLE_N);
    for (int i = 0; i < sample; i++)
        printf("Vehículo %d - Posición: %d\n", i, vehicles[i].pos);
    if (nv > sample)
        printf("... (%d vehículos más)\n", nv - sample);

    for (int j = 0; j < nl; j++)
        printf("Semáforo %d - Estado: %s\n", j, (nl>j ? S(lights[j].state) : "?"));
#else
    printf("Iter %d | thr=%d | L0=%s L1=%s | V0pos=%d\n",
           iter, num_threads,
           (nl>0? S(lights[0].state) : "?"),
           (nl>1? S(lights[1].state) : "?"),
           (nv>0? vehicles[0].pos : -1));
#endif
}

// ----- Bucle principal con equipo persistente + parada anticipada -----
static void simulate_traffic_dynamic(int num_iterations,
    Vehicle *vehicles, int num_vehicles, TrafficLight *lights, int num_lights)
{
    int num_threads = omp_get_max_threads();
    if (num_threads < 2) num_threads = 2;

    omp_set_dynamic(0);

    int streak = 0;
    int moved_count = 0;  // <-- declarar FUERA del parallel para que sea compartida

    #pragma omp parallel num_threads(num_threads) default(none) \
        shared(num_iterations, vehicles, num_vehicles, lights, num_lights, \
               num_threads, ACC_TOTAL, streak, moved_count)
    {
        for (int it = 0; it < num_iterations; it++) {
#ifdef ENABLE_TIMING
            double t0 = omp_get_wtime();
#endif
            #pragma omp single
            for (int i = 0; i < num_lights; i++) step_one_light(&lights[i]);

            // Reiniciar el contador una sola vez por iteración
            #pragma omp single
            moved_count = 0;
            #pragma omp barrier

            // Ahora sí, reduction es válido porque moved_count es compartido en el parallel
            #pragma omp for reduction(+:moved_count) schedule(static, OMP_CHUNK)
            for (int i = 0; i < num_vehicles; i++) {
                int old_pos = vehicles[i].pos;

                Vehicle *v = &vehicles[i];
                TrafficLight *L = &lights[v->target_light_id];
                int stop_cell = L->pos_cell - v->length;
                int next_pos  = v->pos;

                if (v->lane==L->pos_lane &&
                    (L->state==LIGHT_RED || L->state==LIGHT_YELLOW) &&
                    v->pos < L->pos_cell && (v->pos + v->speed) >= stop_cell) {
                    v->waiting = 1;
                    if (stop_cell > v->pos) next_pos = stop_cell;
                } else {
                    v->waiting = 0;
                    int step = (v->speed > 0 ? v->speed : 1);
                    if (step > v->max_speed) step = v->max_speed;

                    int np = v->pos + step;
                    if (np >= ROAD_LENGTH) {   // respawn al inicio
                        np = 0;
                        v->waiting = 0;
                    }
                    next_pos = np;
                }
                v->pos = next_pos;

                moved_count += (v->pos != old_pos);
            }

#ifdef ENABLE_TIMING
            #pragma omp single
            {
                double t1 = omp_get_wtime();
                ACC_TOTAL += (t1 - t0);
            }
#endif

#ifdef VERBOSE
            #pragma omp single
            print_state(it+1, num_threads, vehicles, num_vehicles, lights, num_lights);
#endif

            #pragma omp single
            {
                if (moved_count <= STOP_EPS) streak++;
                else streak = 0;

                if (streak >= STOP_STREAK) {
                    printf("Parada anticipada en iter %d (moved=%d, streak=%d)\n",
                           it+1, moved_count, streak);
                    it = num_iterations - 1;
                }
            }
            #pragma omp barrier
        }
    }

    printf("TIMING: total=%.6fs, iters=%d, avg_per_iter=%.6fus\n",
           ACC_TOTAL, num_iterations, 1e6 * ACC_TOTAL / num_iterations);
}

// ---------------- Programa principal ---------------------
int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    Intersection inter = (Intersection){0};

    init_intersection(&inter, 10000, 8);
    int iters = 1000;
    simulate_traffic_dynamic(iters, inter.vehicles, inter.num_vehicles, inter.lights, inter.num_lights);

    free(inter.vehicles);
    free(inter.lights);
    return 0;
}
