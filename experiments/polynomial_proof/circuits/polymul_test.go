package polyproof

import (
	"encoding/json"
	"math/big"
	"os"
	"testing"

	"github.com/consensys/gnark-crypto/ecc"
	"github.com/consensys/gnark/backend"
	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
	"github.com/consensys/gnark/test"
)

var field = ecc.BN254.ScalarField()

func mustParams(t *testing.T, n int, q *big.Int) Params {
	t.Helper()
	p, err := NewParams(n, q)
	if err != nil {
		t.Fatal(err)
	}
	return p
}

func bigs(xs ...int64) []*big.Int {
	out := make([]*big.Int, len(xs))
	for i, x := range xs {
		out[i] = big.NewInt(x)
	}
	return out
}

func honest(t *testing.T, p Params) (*PolyMul, []*big.Int, []*big.Int, []*big.Int) {
	t.Helper()
	a, b := RandomPoly(p), RandomPoly(p)
	w, err := PolyMulAssignment(p, a, b)
	if err != nil {
		t.Fatal(err)
	}
	c, quot, _ := Witness(p, a, b)
	return w, a, c, quot
}

func solved(p Params, w frontend.Circuit) error {
	return test.IsSolved(NewPolyMul(p), w, field)
}

func cp(xs []frontend.Variable) []frontend.Variable { return append([]frontend.Variable{}, xs...) }

func asBig(v frontend.Variable) *big.Int { return new(big.Int).Set(v.(*big.Int)) }

// 1. The lecture example: (1 + 2X)(3 + X) = 3 + 7X + 2X^2 = 1 + 7X  since X^2 = -1.
func TestLectureExample(t *testing.T) {
	p := mustParams(t, 2, big.NewInt(17))
	w, err := PolyMulAssignment(p, bigs(1, 2), bigs(3, 1))
	if err != nil {
		t.Fatal(err)
	}
	if asBig(w.C[0]).Int64() != 1 || asBig(w.C[1]).Int64() != 7 {
		t.Fatalf("got %v %v", w.C[0], w.C[1])
	}
	if err := solved(p, w); err != nil {
		t.Fatal(err)
	}
	// The plain integer product 3 + 7X (dropping the wrapped term) must not satisfy it.
	bad := *w
	bad.C = []frontend.Variable{big.NewInt(3), big.NewInt(7)}
	if solved(p, &bad) == nil {
		t.Fatal("cyclic/plain product accepted")
	}
}

// 2. Cross-check with reference.py: identical c and quotients, and the circuit accepts them.
func TestCrossCheckReference(t *testing.T) {
	raw, err := os.ReadFile("testdata/vectors.json")
	if err != nil {
		t.Fatal(err)
	}
	var rawCases []map[string]any
	if err := json.Unmarshal(raw, &rawCases); err != nil {
		t.Fatal(err)
	}
	parse := func(v any) []*big.Int {
		var out []*big.Int
		for _, s := range v.([]any) {
			x, _ := new(big.Int).SetString(s.(string), 10)
			out = append(out, x)
		}
		return out
	}
	str := func(v any) *big.Int { x, _ := new(big.Int).SetString(v.(string), 10); return x }
	for i, rc := range rawCases {
		q := str(rc["q"])
		n := int(rc["n"].(float64))
		p := mustParams(t, n, q)
		if p.Off.Cmp(str(rc["offset"])) != 0 || p.QuotBits != int(rc["quot_bits"].(float64)) ||
			p.CoeffBits != int(rc["coeff_bits"].(float64)) || p.MaxRHS.Cmp(str(rc["max_rhs"])) != 0 {
			t.Fatalf("case %d: bounds differ from reference.py", i)
		}
		a, b := parse(rc["a"]), parse(rc["b"])
		c, quot, err := Witness(p, a, b)
		if err != nil {
			t.Fatal(err)
		}
		wantC, wantQ := parse(rc["c"]), parse(rc["quot"])
		for k := range n {
			if c[k].Cmp(wantC[k]) != 0 || quot[k].Cmp(wantQ[k]) != 0 {
				t.Fatalf("case %d (%s, N=%d): coefficient %d differs", i, rc["kind"], n, k)
			}
		}
		w, _ := PolyMulAssignment(p, a, b)
		if err := solved(p, w); err != nil {
			t.Fatalf("case %d: %v", i, err)
		}
	}
	if len(rawCases) < 20 {
		t.Fatalf("only %d cases", len(rawCases))
	}
}

// 3. Negative cases on the constraint system (no proof needed to see they are unsatisfiable).
func TestRejects(t *testing.T) {
	for _, q := range []*big.Int{QSmall, Q32} {
		p := mustParams(t, 8, q)
		w, a, c, quot := honest(t, p)
		if err := solved(p, w); err != nil {
			t.Fatalf("honest witness rejected: %v", err)
		}
		mutate := map[string]func(m *PolyMul){
			"wrong output coefficient": func(m *PolyMul) {
				m.C[3] = new(big.Int).Mod(new(big.Int).Add(c[3], big.NewInt(1)), q)
			},
			"wrong output, quotient re-solved": func(m *PolyMul) {
				// c'_3 = c_3 + 1 and quot'_3 chosen so T = quot' Q + c' holds in F_r:
				// quot' = (T - c') / Q in F_r, which is not a small integer.
				cp1 := new(big.Int).Mod(new(big.Int).Add(c[3], big.NewInt(1)), q)
				tk := new(big.Int).Add(new(big.Int).Mul(quot[3], q), c[3])
				num := new(big.Int).Sub(tk, cp1)
				inv := new(big.Int).ModInverse(q, field)
				m.C[3], m.Quot[3] = cp1, num.Mul(num, inv).Mod(num, field)
			},
			"wrong input": func(m *PolyMul) {
				m.A[0] = new(big.Int).Mod(new(big.Int).Add(a[0], big.NewInt(1)), q)
			},
			"bad quotient": func(m *PolyMul) {
				m.Quot[5] = new(big.Int).Add(quot[5], big.NewInt(1))
			},
			"unreduced output c+Q with quot-1": func(m *PolyMul) {
				// Same integer T, so the equation holds; only the range check catches it.
				m.C[2] = new(big.Int).Add(c[2], q)
				m.Quot[2] = new(big.Int).Sub(quot[2], big.NewInt(1))
			},
			"unreduced input a+Q": func(m *PolyMul) {
				m.A[1] = new(big.Int).Add(a[1], q)
			},
			"negative wrap (field equality only)": func(m *PolyMul) {
				// c_k := S_k as an element of F_r (negative S_k becomes r - |S_k|) and
				// quot_k := Off/Q. Then quot Q + c = Off + S_k = T_k holds in F_r: a circuit
				// that only checked field equality would accept. The range check on c rejects.
				s := SignedSums(a, toBig(m.B))
				neg := -1
				for k := range s {
					if s[k].Sign() < 0 {
						neg = k
						break
					}
				}
				if neg < 0 { // probability ~ 0 for random N=8 inputs; covered deterministically below
					t.Fatal("no negative S_k in this draw")
				}
				m.C[neg] = new(big.Int).Mod(s[neg], field)
				m.Quot[neg] = new(big.Int).Quo(p.Off, q)
			},
		}
		for name, f := range mutate {
			m := *w
			m.A, m.B, m.C, m.Quot = cp(w.A), cp(w.B), cp(w.C), cp(w.Quot)
			f(&m)
			err := solved(p, &m)
			if err == nil {
				t.Errorf("Q=%s: %q accepted", q, name)
			} else if testing.Verbose() {
				t.Logf("Q=%s %-38s rejected: %.90s", q, name, err)
			}
		}
	}
}

func toBig(vs []frontend.Variable) []*big.Int {
	out := make([]*big.Int, len(vs))
	for i, v := range vs {
		out[i] = asBig(v)
	}
	return out
}

// X * X = X^2 = -1 in Z_Q[X]/(X^2+1): S_0 = -1, so c_0 = Q - 1, never the field element -1.
func TestNegativeWrapDeterministic(t *testing.T) {
	p := mustParams(t, 2, QSmall)
	w, err := PolyMulAssignment(p, bigs(0, 1), bigs(0, 1))
	if err != nil {
		t.Fatal(err)
	}
	if asBig(w.C[0]).Cmp(new(big.Int).Sub(QSmall, big.NewInt(1))) != 0 || asBig(w.C[1]).Sign() != 0 {
		t.Fatalf("X*X gave %v, %v", w.C[0], w.C[1])
	}
	if err := solved(p, w); err != nil {
		t.Fatal(err)
	}
	m := *w
	m.C, m.Quot = cp(w.C), cp(w.Quot)
	m.C[0] = new(big.Int).Sub(field, big.NewInt(1)) // -1 in F_r
	m.Quot[0] = new(big.Int).Quo(p.Off, QSmall)     // Off/Q, so quot*Q + c = Off - 1 = T_0 in F_r
	if solved(p, &m) == nil {
		t.Fatal("field-negative output accepted")
	}
}

// 4. Boundary: all coefficients Q-1 gives the largest |S_k|; must still be accepted.
func TestBoundaryMaxCoefficients(t *testing.T) {
	for _, q := range []*big.Int{QSmall, Q32} {
		for _, n := range []int{1, 2, 16, 64} {
			p := mustParams(t, n, q)
			top := make([]*big.Int, n)
			for i := range top {
				top[i] = new(big.Int).Sub(q, big.NewInt(1))
			}
			w, err := PolyMulAssignment(p, top, top)
			if err != nil {
				t.Fatal(err)
			}
			if err := solved(p, w); err != nil {
				t.Fatalf("Q=%s N=%d: %v", q, n, err)
			}
		}
	}
}

// 5. Parameters whose integer bounds would reach r are refused.
func TestRefusesFieldOverflow(t *testing.T) {
	q := new(big.Int).Lsh(big.NewInt(1), 127) // (Q-1)^2 ~ 2^254 > r
	if _, err := NewParams(4, q); err == nil {
		t.Fatal("expected refusal")
	}
}

// 6. Real Groth16 proofs: honest proof verifies; altered public inputs do not.
func TestGroth16RoundTrip(t *testing.T) {
	p := mustParams(t, 8, Q32)
	ccs, err := frontend.Compile(field, r1cs.NewBuilder, NewPolyMul(p))
	if err != nil {
		t.Fatal(err)
	}
	pk, vk, err := groth16.Setup(ccs)
	if err != nil {
		t.Fatal(err)
	}
	w, a, c, _ := honest(t, p)
	full, _ := frontend.NewWitness(w, field)
	proof, err := groth16.Prove(ccs, pk, full)
	if err != nil {
		t.Fatal(err)
	}
	pub, _ := full.Public()
	if err := groth16.Verify(proof, vk, pub); err != nil {
		t.Fatalf("honest proof rejected: %v", err)
	}

	alter := map[string]func(m *PolyMul){
		"output": func(m *PolyMul) { m.C[0] = new(big.Int).Mod(new(big.Int).Add(c[0], big.NewInt(1)), p.Q) },
		"input":  func(m *PolyMul) { m.A[7] = new(big.Int).Mod(new(big.Int).Add(a[7], big.NewInt(1)), p.Q) },
		"swap": func(m *PolyMul) { m.A, m.B = m.B, m.A },
	}
	for name, f := range alter {
		m := *w
		m.A, m.B, m.C = cp(w.A), cp(w.B), cp(w.C)
		f(&m)
		pw, err := frontend.NewWitness(&m, field, frontend.PublicOnly())
		if err != nil {
			t.Fatal(err)
		}
		if name == "swap" && equalVars(w.A, w.B) {
			continue
		}
		if err := groth16.Verify(proof, vk, pw); err == nil {
			t.Errorf("proof verified against altered public %s", name)
		}
	}

	// A prover holding a wrong output cannot produce a proof at all.
	bad := *w
	bad.C = cp(w.C)
	bad.C[4] = new(big.Int).Mod(new(big.Int).Add(c[4], big.NewInt(1)), p.Q)
	badFull, _ := frontend.NewWitness(&bad, field)
	if _, err := groth16.Prove(ccs, pk, badFull); err == nil {
		t.Fatal("prover produced a proof for a false statement")
	}
}

func equalVars(x, y []frontend.Variable) bool {
	for i := range x {
		if asBig(x[i]).Cmp(asBig(y[i])) != 0 {
			return false
		}
	}
	return true
}

// 7. CtPtMul: honest accepted; wrong commitment, wrong output, unreduced plaintext rejected.
func TestCtPtMul(t *testing.T) {
	p := mustParams(t, 4, Q32)
	c0, c1, pt := RandomPoly(p), RandomPoly(p), RandomPoly(p)
	w, err := CtPtMulAssignment(p, c0, c1, pt, RandomSalt())
	if err != nil {
		t.Fatal(err)
	}
	empty := NewCtPtMul(p)
	if err := test.IsSolved(empty, w, field); err != nil {
		t.Fatalf("honest rejected: %v", err)
	}
	mk := func() CtPtMul {
		m := *w
		m.D0, m.D1, m.Pt = cp(w.D0), cp(w.D1), cp(w.Pt)
		return m
	}
	m := mk()
	m.Commit = Commit(RandomSalt(), pt) // right plaintext, different salt
	if test.IsSolved(empty, &m, field) == nil {
		t.Error("wrong commitment accepted")
	}
	m = mk()
	other := RandomPoly(p) // a different plaintext under the original commitment
	d0, q0, _ := Witness(p, c0, other)
	d1, q1, _ := Witness(p, c1, other)
	m.Pt, m.D0, m.D1, m.Quot0, m.Quot1 = vars(other), vars(d0), vars(d1), vars(q0), vars(q1)
	if test.IsSolved(empty, &m, field) == nil {
		t.Error("product with an uncommitted plaintext accepted")
	}
	m = mk()
	m.D1[2] = new(big.Int).Mod(new(big.Int).Add(asBig(w.D1[2]), big.NewInt(1)), p.Q)
	if test.IsSolved(empty, &m, field) == nil {
		t.Error("wrong D1 accepted")
	}
}

// The test.Assert harness also runs the circuit through gnark's own engine checks.
func TestAssertHarness(t *testing.T) {
	assert := test.NewAssert(t)
	p := mustParams(t, 4, QSmall)
	w, _, c, quot := honest(t, p)
	assert.ProverSucceeded(NewPolyMul(p), w, test.WithCurves(ecc.BN254), test.WithBackends(backend.GROTH16))
	bad := *w
	bad.C, bad.Quot = cp(w.C), cp(w.Quot)
	bad.C[0] = new(big.Int).Add(c[0], p.Q)
	bad.Quot[0] = new(big.Int).Sub(quot[0], big.NewInt(1))
	assert.ProverFailed(NewPolyMul(p), &bad, test.WithCurves(ecc.BN254), test.WithBackends(backend.GROTH16))
}
