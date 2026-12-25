# Builds ./main. With a static FLINT 3 under $FLINT_DIR (default ~/opt/flint) the
# binary can use FLINT (~2x faster) and picks, per run, as much of it as free
# RAM allows -- keeping the top of the tree on GMP when memory is short. Without
# FLINT it is the GMP-only build. See README ("FLINT").
FLINT_DIR=${FLINT_DIR:-$HOME/opt/flint}
if [ -f "$FLINT_DIR/lib/libflint.a" ]; then
    g++ -O3 -march=native -DNDEBUG -DUSE_FLINT chudnovsky.cpp \
        -I"$FLINT_DIR/include" -I/usr/local/include \
        -L/usr/local/lib -Wl,-rpath=/usr/local/lib \
        "$FLINT_DIR/lib/libflint.a" -lmpfr -lgmp -lpthread -fopenmp -o main
else
    echo "FLINT not found in $FLINT_DIR: building the GMP-only main"
    g++ -O3 -march=native -DNDEBUG chudnovsky.cpp \
        -I/usr/local/include -L/usr/local/lib -Wl,-rpath=/usr/local/lib \
        -lgmp -fopenmp -o main
fi
ldd main | grep gmp   # verify /usr/local/lib
