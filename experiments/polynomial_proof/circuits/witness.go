package polyproof

import (
	"crypto/rand"
	"fmt"
	"math/big"

	"github.com/consensys/gnark-crypto/ecc"
	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
	"github.com/consensys/gnark-crypto/ecc/bn254/fr/mimc"
	"github.com/consensys/gnark/frontend"
)

// SignedSums returns S_k = sum_{i+j=k} a_i b_j - sum_{i+j=k+N} a_i b_j as exact integers.
func SignedSums(a, b []*big.Int) []*big.Int {
	n := len(a)
	s := make([]*big.Int, n)
	for k := range n {
		s[k] = new(big.Int)
	}
	var t big.Int
	for i := range n {
		for j := range n {
			t.Mul(a[i], b[j])
			if k := i + j; k < n {
				s[k].Add(s[k], &t)
			} else {
				s[k-n].Sub(s[k-n], &t)
			}
		}
	}
	return s
}

// Witness returns (c, quot) with S_k + Off = quot_k Q + c_k and 0 <= c_k < Q.
func Witness(p Params, a, b []*big.Int) (c, quot []*big.Int, err error) {
	if len(a) != p.N || len(b) != p.N {
		return nil, nil, fmt.Errorf("need %d coefficients", p.N)
	}
	for _, x := range append(append([]*big.Int{}, a...), b...) {
		if x.Sign() < 0 || x.Cmp(p.Q) >= 0 {
			return nil, nil, fmt.Errorf("input %s not reduced mod Q", x)
		}
	}
	for _, s := range SignedSums(a, b) {
		t := new(big.Int).Add(s, p.Off)
		qk, ck := new(big.Int).QuoRem(t, p.Q, new(big.Int)) // t >= 0, so truncation = floor
		if t.Sign() < 0 || qk.BitLen() > p.QuotBits {
			return nil, nil, fmt.Errorf("bound violated: T=%s", t)
		}
		c, quot = append(c, ck), append(quot, qk)
	}
	return c, quot, nil
}

// RandomPoly draws N coefficients uniformly from [0, Q) with crypto/rand.
func RandomPoly(p Params) []*big.Int {
	out := make([]*big.Int, p.N)
	for i := range out {
		x, err := rand.Int(rand.Reader, p.Q)
		if err != nil {
			panic(err)
		}
		out[i] = x
	}
	return out
}

// Commit computes MiMC(salt, p_0, ..., p_{N-1}) natively, matching CtPtMul.Define.
// N is a circuit constant, so the input length is fixed and needs no length prefix.
func Commit(salt *big.Int, pt []*big.Int) *big.Int {
	h := mimc.NewMiMC()
	for _, x := range append([]*big.Int{salt}, pt...) {
		var e fr.Element
		e.SetBigInt(x)
		b := e.Bytes()
		h.Write(b[:])
	}
	return new(big.Int).SetBytes(h.Sum(nil))
}

// RandomSalt is a uniformly random field element.
func RandomSalt() *big.Int {
	x, err := rand.Int(rand.Reader, ecc.BN254.ScalarField())
	if err != nil {
		panic(err)
	}
	return x
}

func vars(xs []*big.Int) []frontend.Variable {
	out := make([]frontend.Variable, len(xs))
	for i, x := range xs {
		out[i] = new(big.Int).Set(x)
	}
	return out
}

// PolyMulAssignment builds an honest assignment for c = a*b.
func PolyMulAssignment(p Params, a, b []*big.Int) (*PolyMul, error) {
	c, quot, err := Witness(p, a, b)
	if err != nil {
		return nil, err
	}
	return &PolyMul{A: vars(a), B: vars(b), C: vars(c), Quot: vars(quot), P: p}, nil
}

// CtPtMulAssignment builds an honest assignment for (d0, d1) = (c0*pt, c1*pt).
func CtPtMulAssignment(p Params, c0, c1, pt []*big.Int, salt *big.Int) (*CtPtMul, error) {
	d0, q0, err := Witness(p, c0, pt)
	if err != nil {
		return nil, err
	}
	d1, q1, err := Witness(p, c1, pt)
	if err != nil {
		return nil, err
	}
	return &CtPtMul{C0: vars(c0), C1: vars(c1), D0: vars(d0), D1: vars(d1),
		Commit: Commit(salt, pt), Pt: vars(pt), Salt: new(big.Int).Set(salt),
		Quot0: vars(q0), Quot1: vars(q1), P: p}, nil
}
