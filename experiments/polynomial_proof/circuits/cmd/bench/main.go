// Command bench measures ONE configuration (circuit, N, Q) and prints one CSV row.
// Run one process per configuration so peak RSS is per configuration.
//
//	go run ./cmd/bench -circuit polymul -n 64 -q 32 -reps 5
//
// The Groth16 setup here is a local development setup: this process knows the toxic waste.
package main

import (
	"bytes"
	"flag"
	"fmt"
	"math/big"
	"os"
	"sort"
	"syscall"
	"time"

	"github.com/consensys/gnark-crypto/ecc"
	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/constraint"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
	"github.com/consensys/gnark/frontend/cs/scs"
	"github.com/consensys/gnark/logger"
	"github.com/rs/zerolog"

	polyproof "ciphersearch/polyproof"
)

const header = "circuit,n,q_bits,constraints,plonk_constraints,public_inputs,secret_inputs," +
	"compile_ms,setup_ms,witness_ms,prove_ms,prove_ms_min,verify_ms,verify_ms_min," +
	"proof_bytes,vk_bytes,pk_bytes,peak_rss_mb,reps,all_verified"

func ms(d time.Duration) float64 { return float64(d.Microseconds()) / 1000 }

func median(xs []float64) float64 {
	s := append([]float64{}, xs...)
	sort.Float64s(s)
	if len(s)%2 == 1 {
		return s[len(s)/2]
	}
	return (s[len(s)/2-1] + s[len(s)/2]) / 2
}

func minimum(xs []float64) float64 {
	m := xs[0]
	for _, x := range xs {
		m = min(m, x)
	}
	return m
}

func main() {
	circuit := flag.String("circuit", "polymul", "polymul or ctptmul")
	n := flag.Int("n", 8, "ring dimension N")
	qName := flag.String("q", "32", "17 (Q=65537) or 32 (Q=4293918721)")
	reps := flag.Int("reps", 5, "prove/verify repetitions")
	printHeader := flag.Bool("header", false, "print the CSV header and exit")
	flag.Parse()
	if *printHeader {
		fmt.Println(header)
		return
	}
	logger.Set(zerolog.New(os.Stderr).Level(zerolog.Disabled))

	q := map[string]*big.Int{"17": polyproof.QSmall, "32": polyproof.Q32}[*qName]
	if q == nil {
		fail(fmt.Errorf("unknown -q %s", *qName))
	}
	p, err := polyproof.NewParams(*n, q)
	fail(err)
	field := ecc.BN254.ScalarField()

	var empty frontend.Circuit
	makeAssignment := func() frontend.Circuit {
		switch *circuit {
		case "polymul":
			w, err := polyproof.PolyMulAssignment(p, polyproof.RandomPoly(p), polyproof.RandomPoly(p))
			fail(err)
			return w
		case "ctptmul":
			w, err := polyproof.CtPtMulAssignment(p, polyproof.RandomPoly(p), polyproof.RandomPoly(p),
				polyproof.RandomPoly(p), polyproof.RandomSalt())
			fail(err)
			return w
		}
		fail(fmt.Errorf("unknown circuit %s", *circuit))
		return nil
	}
	switch *circuit {
	case "polymul":
		empty = polyproof.NewPolyMul(p)
	case "ctptmul":
		empty = polyproof.NewCtPtMul(p)
	default:
		fail(fmt.Errorf("unknown circuit %s", *circuit))
	}

	t0 := time.Now()
	ccs, err := frontend.Compile(field, r1cs.NewBuilder, empty)
	fail(err)
	compile := time.Since(t0)

	sccs, err := frontend.Compile(field, scs.NewBuilder, empty)
	fail(err)
	plonkConstraints := sccs.GetNbConstraints()
	sccs = nil

	t0 = time.Now()
	pk, vk, err := groth16.Setup(ccs)
	fail(err)
	setup := time.Since(t0)

	var proveT, verifyT, witnessT []float64
	var proofBytes int
	allOK := true
	for range *reps {
		t0 = time.Now()
		full, err := frontend.NewWitness(makeAssignment(), field)
		fail(err)
		witnessT = append(witnessT, ms(time.Since(t0)))
		pub, err := full.Public()
		fail(err)

		t0 = time.Now()
		proof, err := groth16.Prove(ccs, pk, full)
		fail(err)
		proveT = append(proveT, ms(time.Since(t0)))

		t0 = time.Now()
		err = groth16.Verify(proof, vk, pub)
		verifyT = append(verifyT, ms(time.Since(t0)))
		if err != nil {
			allOK = false
		}
		var buf bytes.Buffer
		_, err = proof.WriteTo(&buf)
		fail(err)
		proofBytes = buf.Len()
	}
	var vkBuf, pkBuf bytes.Buffer
	_, err = vk.WriteTo(&vkBuf)
	fail(err)
	_, err = pk.WriteTo(&pkBuf)
	fail(err)

	var ru syscall.Rusage
	fail(syscall.Getrusage(syscall.RUSAGE_SELF, &ru))
	rss := float64(ru.Maxrss) / (1 << 20) // macOS reports bytes

	nPub, nSec := publicSecret(ccs)
	fmt.Printf("%s,%d,%d,%d,%d,%d,%d,%.2f,%.2f,%.3f,%.3f,%.3f,%.3f,%.3f,%d,%d,%d,%.1f,%d,%t\n",
		*circuit, *n, q.BitLen(), ccs.GetNbConstraints(), plonkConstraints, nPub, nSec,
		ms(compile), ms(setup), median(witnessT), median(proveT), minimum(proveT),
		median(verifyT), minimum(verifyT), proofBytes, vkBuf.Len(), pkBuf.Len(), rss, *reps, allOK)
}

func publicSecret(ccs constraint.ConstraintSystem) (int, int) {
	return ccs.GetNbPublicVariables() - 1, ccs.GetNbSecretVariables() // minus the constant "one" wire
}

func fail(err error) {
	if err != nil {
		fmt.Fprintln(os.Stderr, "bench:", err)
		os.Exit(1)
	}
}
