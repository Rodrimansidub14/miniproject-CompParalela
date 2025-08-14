
CC      := gcc
CFLAGS  := -O3 -march=native -Wall -Wextra
OMP     := -fopenmp

# Macros comunes (ajústalas en la línea o desde 'make VAR=...')
DEFS    := -DNDEBUG -DENABLE_TIMING -DNO_SLEEP -UVERBOSE
# Ajustes de este paso (b y c)
DEFS   += -DOMP_CHUNK=64 -DSTOP_EPS=0 -DSTOP_STREAK=3

all: paralela_fast secuencial_fast

paralela_fast: simulacion_paralela.c
	$(CC) $(CFLAGS) $(OMP) $(DEFS) $< -o $@

secuencial_fast: simulacion_secuencial.c
	$(CC) $(CFLAGS) $(DEFS) $< -o $@

clean:
	rm -f paralela_fast secuencial_fast
