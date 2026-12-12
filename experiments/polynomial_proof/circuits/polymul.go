// Package polyproof is an EDUCATIONAL Groth16 circuit for one negacyclic polynomial
// multiplication c = a * b in R_Q = Z_Q[X]/(X^N + 1).
//
// Scope (read before citing any number produced from this package):
//
//   - It proves ONE ring multiplication with toy parameters (N <= a few hundred, a single
//     prime Q of 17 or 32 bits). CKKS in CipherSearch uses N = 8192 and an RNS modulus that
//     is a product of 40-60-bit primes, plus rotations, rescaling and key switching. None of
//     that is proved here, and no proof here says anything about a ciphertext the real
//     server produced.
//   - The Groth16 setup is run by the benchmark itself (groth16.Setup), so whoever ran it
//     knows the toxic waste and could forge proofs. That is a development setup, not a
//     trusted-setup ceremony.
//   - BN254 targets roughly 100 bits of security today (below the 128 it was designed for).
//
// The mathematical point the circuit gets right is that the SNARK's native field F_r
// (r ~ 2^254) is not Z_Q. Checking a*b == c in F_r would prove nothing about arithmetic
// mod Q. Instead every coefficient is range-checked and the reduction mod Q is written as
// an integer equation whose two sides provably stay below r, so equality in F_r implies
// equality over the integers. See reference.py and README.md for the bound derivation.
package polyproof

import (
	"errors"
	"fmt"
	"math/big"

	"github.com/consensys/gnark-crypto/ecc"
	"github.com/consensys/gnark/frontend"
	stdmimc "github.com/consensys/gnark/std/hash/mimc"
)

// Educational moduli, identical to reference.py. Not CKKS security parameters.
var (
	QSmall = big.NewInt(65537)      // 2^16 + 1
	Q32    = big.NewInt(4293918721) // 2^32 - 2^20 + 1
)

// Params fixes N, Q and the derived bounds. They are compiled into the circuit as constants.
type Params struct {
	N         int
	Q         *big.Int
	Off       *big.Int // multiple of Q with Off >= (N-1)(Q-1)^2, so S_k + Off >= 0
	QuotBits  int      // every quotient lies in [0, 2^QuotBits)
	CoeffBits int      // bit length of Q-1; used for the two-sided check 0 <= x <= Q-1
	MaxRHS    *big.Int // (2^QuotBits - 1) Q + Q - 1, the largest value quot*Q + c can take
	MaxT      *big.Int // N (Q-1)^2 + Off, the largest value S_k + Off can take
}

// NewParams computes the bounds and refuses any (N, Q) for which either side of
// T_k = quot_k Q + c_k could reach the field modulus r, because then equality in F_r
// would no longer imply equality over the integers.
func NewParams(n int, q *big.Int) (Params, error) {
	if n < 1 || q.Sign() <= 0 {
		return Params{}, errors.New("need N >= 1 and Q > 0")
	}
	qm1 := new(big.Int).Sub(q, big.NewInt(1))
	sq := new(big.Int).Mul(qm1, qm1)

	// Off = Q * ceil((N-1)(Q-1)^2 / Q)
	low := new(big.Int).Mul(big.NewInt(int64(n-1)), sq)
	ceil := new(big.Int).Add(low, qm1)
	ceil.Quo(ceil, q)
	off := new(big.Int).Mul(q, ceil)

	maxT := new(big.Int).Mul(big.NewInt(int64(n)), sq)
	maxT.Add(maxT, off)
	quotMax := new(big.Int).Quo(maxT, q)
	quotBits := quotMax.BitLen()

	maxRHS := new(big.Int).Lsh(big.NewInt(1), uint(quotBits))
	maxRHS.Sub(maxRHS, big.NewInt(1))
	maxRHS.Mul(maxRHS, q)
	maxRHS.Add(maxRHS, qm1)

	r := ecc.BN254.ScalarField()
	if maxRHS.Cmp(r) >= 0 || maxT.Cmp(r) >= 0 {
		return Params{}, fmt.Errorf("N=%d, Q=%s: integer bounds reach the field modulus", n, q)
	}
	return Params{N: n, Q: new(big.Int).Set(q), Off: off, QuotBits: quotBits,
		CoeffBits: qm1.BitLen(), MaxRHS: maxRHS, MaxT: maxT}, nil
}

// rangeCheck asserts 0 <= x <= Q-1 as integers: x has CoeffBits bits and so does Q-1-x.
// If x >= Q, then Q-1-x is a "negative" field element close to r, which has ~254 bits.
func rangeCheck(api frontend.API, p Params, x frontend.Variable) {
	api.ToBinary(x, p.CoeffBits)
	api.ToBinary(api.Sub(new(big.Int).Sub(p.Q, big.NewInt(1)), x), p.CoeffBits)
}

// assertNegacyclic constrains c = a*b in Z_Q[X]/(X^N+1), given range-checked a and b.
func assertNegacyclic(api frontend.API, p Params, a, b, c, quot []frontend.Variable) {
	n := p.N
	prods := make([][]frontend.Variable, n)
	for i := range n {
		prods[i] = make([]frontend.Variable, n)
		for j := range n {
			prods[i][j] = api.Mul(a[i], b[j]) // one R1CS constraint each: N^2 in total
		}
	}
	for k := range n {
		// T_k = Off + sum_{i+j=k} a_i b_j - sum_{i+j=k+N} a_i b_j   (linear: no constraints)
		t := frontend.Variable(p.Off)
		for i := range n {
			if j := k - i; j >= 0 {
				t = api.Add(t, prods[i][j])
			} else {
				t = api.Sub(t, prods[i][j+n])
			}
		}
		rangeCheck(api, p, c[k])
		api.ToBinary(quot[k], p.QuotBits)
		api.AssertIsEqual(t, api.Add(api.Mul(quot[k], p.Q), c[k]))
	}
}

// PolyMul: public a, b, c; private quotients. Proves c = a*b mod (X^N+1, Q).
// Nothing is hidden: the statement is fully public, so this is a succinctly verifiable
// computation, not a zero-knowledge statement about secret data.
type PolyMul struct {
	A, B, C []frontend.Variable `gnark:",public"`
	Quot    []frontend.Variable
	P       Params `gnark:"-"`
}

func NewPolyMul(p Params) *PolyMul {
	return &PolyMul{A: make([]frontend.Variable, p.N), B: make([]frontend.Variable, p.N),
		C: make([]frontend.Variable, p.N), Quot: make([]frontend.Variable, p.N), P: p}
}

func (c *PolyMul) Define(api frontend.API) error {
	for i := range c.P.N {
		rangeCheck(api, c.P, c.A[i])
		rangeCheck(api, c.P, c.B[i])
	}
	assertNegacyclic(api, c.P, c.A, c.B, c.C, c.Quot)
	return nil
}

// CtPtMul: a ciphertext-times-plaintext product, the operation CipherSearch's server runs
// once per database row (c0*p, c1*p), on ONE RNS limb with toy parameters.
// Public: the input ciphertext (C0, C1), the output (D0, D1), and Commit = MiMC(Salt, P).
// Private: the plaintext polynomial P, the salt and the quotients.
//
// Groth16 is zero-knowledge, so the proof reveals nothing about P beyond the public
// statement. Binding of Commit to P rests on MiMC behaving as a collision-resistant hash
// (a heuristic assumption); hiding rests on the random salt. Commit is only meaningful if
// the client obtained it from a trusted source, exactly like the Merkle root.
type CtPtMul struct {
	C0, C1, D0, D1 []frontend.Variable `gnark:",public"`
	Commit         frontend.Variable   `gnark:",public"`
	Pt             []frontend.Variable
	Salt           frontend.Variable
	Quot0, Quot1   []frontend.Variable
	P              Params `gnark:"-"`
}

func NewCtPtMul(p Params) *CtPtMul {
	mk := func() []frontend.Variable { return make([]frontend.Variable, p.N) }
	return &CtPtMul{C0: mk(), C1: mk(), D0: mk(), D1: mk(), Pt: mk(), Quot0: mk(), Quot1: mk(), P: p}
}

func (c *CtPtMul) Define(api frontend.API) error {
	for i := range c.P.N {
		rangeCheck(api, c.P, c.C0[i])
		rangeCheck(api, c.P, c.C1[i])
		rangeCheck(api, c.P, c.Pt[i])
	}
	h, err := stdmimc.NewMiMC(api)
	if err != nil {
		return err
	}
	h.Write(c.Salt)
	h.Write(c.Pt...)
	api.AssertIsEqual(h.Sum(), c.Commit)

	assertNegacyclic(api, c.P, c.C0, c.Pt, c.D0, c.Quot0)
	assertNegacyclic(api, c.P, c.C1, c.Pt, c.D1, c.Quot1)
	return nil
}
