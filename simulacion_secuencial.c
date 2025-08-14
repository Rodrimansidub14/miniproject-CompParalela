/*
  Simulación de tráfico (versión secuencial)
  - Modelo simple de vehículos avanzando en carriles y semáforos cíclicos.
  - La simulación progresa en "ticks" discretos.
*/

#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* ===== Paso 7: Macros de control =====    
   Activa/desactiva instrumentación sin tocar el código.
    */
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

#ifdef _WIN32
  #include <windows.h>
  #define SLEEP_1S() Sleep(1000)
#else
  #include <unistd.h>
  #define SLEEP_1S() sleep(1)
#endif

// ---------------- Parámetros del entorno ----------------
#define MAX_VEHICLES  1000
#define MAX_LIGHTS    16
#define MAX_LANES     8
#define ROAD_LENGTH   1000
#define VERBOSE 1

/* ===== Utilidades de tiempo (Paso 7) ===== */
#ifdef _OPENMP
  #include <omp.h>
#endif

static inline double now_sec(void) {
#ifdef _OPENMP
    return omp_get_wtime();
#else
    return (double)clock() / CLOCKS_PER_SEC;
#endif
}
#ifndef STOP_EPS
  #define STOP_EPS 0          // 0 = parada estricta (sin movimientos)
#endif
#ifndef STOP_STREAK
  #define STOP_STREAK 3       // nº ticks seguidos cumpliendo el criterio
#endif
#ifndef SAMPLE_N
  #define SAMPLE_N 20         // nº de vehículos a imprimir como muestra
#endif
// Acumuladores de tiempo (para reporte al final)
static double ACC_LIGHTS = 0.0, ACC_MOVE = 0.0, ACC_TOTAL = 0.0;

// ---------------- Tipos base del modelo -----------------
typedef enum { LIGHT_RED=0, LIGHT_GREEN=1, LIGHT_YELLOW=2 } LightState;
typedef enum { DIR_NORTH=0, DIR_EAST=1, DIR_SOUTH=2, DIR_WEST=3 } Direction;

static const char* S(LightState s) {
    return (s==LIGHT_RED) ? "ROJO" :
           (s==LIGHT_GREEN) ? "VERDE" : "AMARILLO";
}

// ---------------- Estructuras principales ----------------
// Semáforo: estado actual, posición en un carril y duraciones por fase.
typedef struct {
    int           id;
    LightState    state;
    int           pos_lane;          // carril que controla
    int           pos_cell;          // celda del carril donde está la línea de alto
    int           t_in_state;        // tiempo acumulado en el estado actual (ticks)
    int           duration_red;
    int           duration_green;
    int           duration_yellow;
} TrafficLight;

// Vehículo: posición, velocidad y semáforo objetivo (el más relevante de su carril).
typedef struct {
    int id, lane, pos, length;
    int speed, max_speed;
    int target_light_id;
    int waiting;                     // 1 si detenido por semáforo; 0 si avanza
} Vehicle;

// Intersección: estado global de la simulación para un cruce/carretera.
typedef struct {
    int           num_lanes;
    int           road_length;
    int           num_lights;
    TrafficLight* lights;
    Vehicle*      vehicles;
    int           num_vehicles;
    int           lane_light_map[MAX_LANES];         // carril -> id de semáforo
} Intersection;

// ---------------- Inicialización ----------------
// Crea vehículos y semáforos. Coloca cada semáforo en la mitad de su carril.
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

    // Semáforos: ciclo simple ROJO→VERDE→AMARILLO con duraciones fijas.
    for (int i = 0; i < num_lights; i++) {
        inter->lights[i].id              = i;
        inter->lights[i].state           = rand() % 3;   // arranque pseudoaleatorio
        inter->lights[i].duration_red    = 3;
        inter->lights[i].duration_green  = 3;
        inter->lights[i].duration_yellow = 1;
        inter->lights[i].t_in_state      = 0;
        inter->lights[i].pos_lane        = i % inter->num_lanes;
        inter->lights[i].pos_cell        = inter->road_length / 2;
        inter->lane_light_map[ inter->lights[i].pos_lane ] = i;
    }

    // Vehículos: repartidos por carriles; velocidad constante simple.
    for (int i = 0; i < num_vehicles; i++) {
        inter->vehicles[i].id              = i;
        inter->vehicles[i].lane            = i % inter->num_lanes;
        inter->vehicles[i].pos             = rand() % inter->road_length;
        inter->vehicles[i].length          = 1;
        inter->vehicles[i].speed           = 1;
        inter->vehicles[i].max_speed       = 2;
        inter->vehicles[i].waiting         = 0;
        inter->vehicles[i].target_light_id = inter->lane_light_map[ inter->vehicles[i].lane ];
    }
}

// ---------------- Semáforos (Paso 3) ---------------------
// Avanza el temporizador del estado actual y realiza el cambio si vence la duración.
// O(1) por semáforo, sin dependencias entre semáforos.
static inline void step_one_light(TrafficLight *L) {
    L->t_in_state++;
    int limit = (L->state == LIGHT_RED)    ? L->duration_red
             : (L->state == LIGHT_GREEN)  ? L->duration_green
                                          : L->duration_yellow;

    if (L->t_in_state >= limit) {
        L->t_in_state = 0;
        if      (L->state == LIGHT_RED)    L->state = LIGHT_GREEN;
        else if (L->state == LIGHT_GREEN)  L->state = LIGHT_YELLOW;
        else                                L->state = LIGHT_RED;
    }
}

// Recorre todos los semáforos y actualiza su estado.
static void update_traffic_lights(TrafficLight *lights, int num_lights) {
    for (int i = 0; i < num_lights; i++) step_one_light(&lights[i]);
}

// ---------------- Vehículos (Paso 4) ---------------------
// Regla simple de movimiento:
// - Si el semáforo de su carril está por delante y en ROJO o AMARILLO, frena en la línea de alto.
// - En otro caso, avanza con su velocidad limitada por max_speed.
// O(1) por vehículo; aquí no se modelan interacciones entre vehículos.
static int move_vehicles(Vehicle *vehicles, int num_vehicles, TrafficLight *lights) {
    int moved_count = 0;

    for (int i = 0; i < num_vehicles; i++) {
        Vehicle *v = &vehicles[i];
        int old_pos = v->pos;

        TrafficLight *L = &lights[v->target_light_id];
        int stop_cell = L->pos_cell - v->length;
        int next_pos  = v->pos;

        // Condición de alto: acercándose a la línea y el semáforo no está en VERDE
        if (v->lane == L->pos_lane &&
            (L->state == LIGHT_RED || L->state == LIGHT_YELLOW) &&
            v->pos < L->pos_cell && (v->pos + v->speed) >= stop_cell) {
            v->waiting = 1;
            if (stop_cell > v->pos) next_pos = stop_cell;   // avanza hasta la línea
        } else {
            // Avance normal con límite de velocidad
            v->waiting = 0;
            int step = (v->speed > 0 ? v->speed : 1);
            if (step > v->max_speed) step = v->max_speed;

            // (b) Respawn: al pasar el final, reaparece en 0
            int np = v->pos + step;
            if (np >= ROAD_LENGTH) {
                np = 0;
                v->waiting = 0;
            }
            next_pos = np;
        }

        v->pos = next_pos;
        if (v->pos != old_pos) moved_count++;
    }

    return moved_count;
}

/* ===== Validador de estado por tick (Paso 7) ===== */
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

// ---------------- Impresión y Bucle -----------------------
static void print_state(int iter, int num_threads,
    Vehicle *vehicles, int nv,
    TrafficLight *lights, int nl)
{
(void)num_threads;
#ifdef VERBOSE
printf("Iteración %d\n", iter);
int sample = (nv < SAMPLE_N ? nv : SAMPLE_N);
for (int i = 0; i < sample; i++)
printf("Vehículo %d - Posición: %d\n", i, vehicles[i].pos);
if (nv > sample)
printf("... (%d vehículos más)\n", nv - sample);
for (int j = 0; j < nl; j++)
printf("Semáforo %d - Estado: %s\n", j, (nl>j ? S(lights[j].state) : "?"));
#else
printf("Iter %d | L0=%s L1=%s | V0pos=%d\n",
iter,
(nl>0? S(lights[0].state) : "?"),
(nl>1? S(lights[1].state) : "?"),
(nv>0? vehicles[0].pos : -1));
#endif
}

// Bucle principal: por cada tick actualiza semáforos y mueve vehículos.
// (Instrumentado para medir tiempos y validar invariantes si se activan).
static void simulate_traffic(int num_iterations, Vehicle *vehicles, int num_vehicles,
    TrafficLight *lights, int num_lights)
{
int streak = 0;  // racha de ticks cumpliendo el criterio de parada

for (int i = 0; i < num_iterations; i++) {
#ifdef ENABLE_TIMING
double t0 = now_sec();
#endif
update_traffic_lights(lights, num_lights);
#ifdef ENABLE_TIMING
double t1 = now_sec();
#endif
int moved = move_vehicles(vehicles, num_vehicles, lights);
#ifdef ENABLE_TIMING
double t2 = now_sec();
ACC_LIGHTS += (t1 - t0);
ACC_MOVE   += (t2 - t1);
ACC_TOTAL  += (t2 - t0);
#endif

#ifdef ENABLE_CHECKS
int errs = validate_tick(vehicles, num_vehicles, lights, num_lights);
if (errs) { fprintf(stderr, "[CHECK] iter %d: %d errores\n", i+1, errs); break; }
#endif

print_state(i+1, -1, vehicles, num_vehicles, lights, num_lights);
#ifndef NO_SLEEP
SLEEP_1S();
#endif

// (c) Parada anticipada por racha
if (moved <= STOP_EPS) streak++;
else streak = 0;

if (streak >= STOP_STREAK) {
printf("Parada anticipada en iter %d (moved=%d, streak=%d)\n",
i+1, moved, streak);
break;
}
}

#ifdef ENABLE_TIMING
if (ACC_TOTAL > 0.0) {
printf("TIMING (secuencial): luces=%.6fs (%.1f%%), vehiculos=%.6fs (%.1f%%), total=%.6fs\n",
ACC_LIGHTS, 100.0*ACC_LIGHTS/ACC_TOTAL,
ACC_MOVE,   100.0*ACC_MOVE/ACC_TOTAL,
ACC_TOTAL);
}
#endif
}

// ---------------- Programa principal ---------------------
int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0); 
    Intersection inter = (Intersection){0};

    init_intersection(&inter, 20, 4);

    int iters =1000;
    simulate_traffic(iters, inter.vehicles, inter.num_vehicles, inter.lights, inter.num_lights);

    free(inter.vehicles);
    free(inter.lights);
    return 0;
}

