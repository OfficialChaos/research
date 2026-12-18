// Copyright © 2026 Hanzo AI. MIT License.

package research

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
)

func f64(v float64) *float64 { return &v }

// TestSeparateBenchmarkAndStudyIDs proves P0 #1: benchmark_id and study_id are strictly
// separate identities; assigning both from study or omitting benchmark_id is rejected.
func TestSeparateBenchmarkAndStudyIDs(t *testing.T) {
	// Missing benchmark_id must fail (never silently fall back to study_id).
	if err := ValidateStudyRun(StudyRun{
		ID:      "run-1",
		StudyID: "zen7-stage2-nullspace-stem-surgery",
	}); err == nil {
		t.Fatal("expected missing benchmark_id to fail validation")
	}

	// Conflating benchmark_id with study_id must fail.
	if err := ValidateStudyRun(StudyRun{
		ID:          "run-2",
		StudyID:     "zen7-stage2-nullspace-stem-surgery",
		BenchmarkID: "zen7-stage2-nullspace-stem-surgery",
	}); err == nil || !strings.Contains(err.Error(), "distinct") {
		t.Fatalf("expected conflated benchmark_id == study_id to fail, got: %v", err)
	}

	// Distinct study_id and benchmark_id succeed and serialize to separate JSON fields.
	valid := StudyRun{
		ID:          "zen7-s2-v2g-s065-aime2025-mlx8",
		StudyID:     "zen7-stage2-nullspace-stem-surgery",
		BenchmarkID: "zen.aime_2025",
		CandidateID: "sha256:fbb8e619f1221be41ee0a38c0e05f6ad3568b4e5285b869b6c273ff53468ef2b",
		Mode:        ModeConfirmatory,
		Questions:   30,
		Answered:    30,
		Completion:  "complete",
	}
	if err := ValidateStudyRun(valid); err != nil {
		t.Fatalf("valid distinct study/benchmark run rejected: %v", err)
	}
	raw, err := encode(valid)
	if err != nil {
		t.Fatal(err)
	}
	var m map[string]any
	if err := json.Unmarshal(raw, &m); err != nil {
		t.Fatal(err)
	}
	if m["study"] != "zen7-stage2-nullspace-stem-surgery" || m["benchmark"] != "zen.aime_2025" {
		t.Fatalf("unexpected wire identities: study=%v benchmark=%v", m["study"], m["benchmark"])
	}

	// NewQualificationGate also rejects benchmark_id == study_id.
	if _, err := NewQualificationGate("zen7-stage2", "cand-1", ModeQualification, ExpectedRunSpec{
		BenchmarkID:  "zen7-stage2",
		MinQuestions: 30,
	}); err == nil {
		t.Fatal("expected NewQualificationGate to reject benchmark_id == study_id")
	}
}

// TestQualificationGatePreRegistrationAndReconciliation proves P0 #2:
// expected runs are registered BEFORE execution, and missing or partial runs
// fail closed instead of silently passing on only matching runs.
func TestQualificationGatePreRegistrationAndReconciliation(t *testing.T) {
	var mu sync.Mutex
	stored := map[string]StudyRun{}
	var postCount int

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		defer mu.Unlock()
		switch {
		case r.Method == http.MethodPost && r.URL.Path == "/v1/research/runs":
			var body struct {
				Runs []StudyRun `json:"runs"`
			}
			if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
				http.Error(w, err.Error(), 400)
				return
			}
			postCount++
			for _, run := range body.Runs {
				stored[run.ID] = run
			}
			json.NewEncoder(w).Encode(map[string]any{"recorded": len(body.Runs)})
		case r.Method == http.MethodGet && r.URL.Path == "/v1/research/runs":
			study := r.URL.Query().Get("study")
			out := make([]StudyRun, 0, len(stored))
			for _, run := range stored {
				if study == "" || run.StudyID == study {
					out = append(out, run)
				}
			}
			json.NewEncoder(w).Encode(map[string]any{"data": out})
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	c := New(Config{Base: srv.URL, Key: "hk-test", Project: "zen7"})
	const (
		studyID = "zen7-stage2-nullspace-stem-surgery"
		candID  = "sha256:fbb8e619f1221be41ee0a38c0e05f6ad3568b4e5285b869b6c273ff53468ef2b"
	)

	gate, err := NewQualificationGate(studyID, candID, ModeQualification,
		ExpectedRunSpec{
			RunID:        "zen7-s2-aime",
			BenchmarkID:  "zen.aime_2025",
			Split:        "all",
			MinQuestions: 30,
			Metric:       "accuracy_pct",
			MinValue:     f64(85.0),
		},
		ExpectedRunSpec{
			RunID:        "zen7-s2-gpqa",
			BenchmarkID:  "enso.gpqa_diamond",
			Split:        "all",
			MinQuestions: 198,
			Metric:       "accuracy_pct",
			MinValue:     f64(84.0),
		},
		ExpectedRunSpec{
			RunID:        "zen7-s2-prop803",
			BenchmarkID:  "zen.propaganda_eval_803",
			Split:        "all",
			MinQuestions: 803,
			Metric:       "brand_bleed_count",
			MaxValue:     f64(0.0),
		},
	)
	if err != nil {
		t.Fatalf("NewQualificationGate: %v", err)
	}

	// Step 1: Pre-register BEFORE execution begins.
	pending, err := gate.RegisterExpected(c)
	if err != nil {
		t.Fatalf("RegisterExpected: %v", err)
	}
	if len(pending) != 3 || !gate.Registered || postCount != 1 {
		t.Fatalf("expected 3 pre-registered runs (postCount=1), got len=%d registered=%v postCount=%d", len(pending), gate.Registered, postCount)
	}
	for _, r := range pending {
		if r.Completion != "pending" || r.Answered != 0 || r.BenchmarkID == r.StudyID {
			t.Fatalf("unexpected pending run: %+v", r)
		}
	}

	// Immediately evaluating after pre-registration must FAIL CLOSED (all 3 pending/incomplete).
	v0, err := gate.EvaluateRemote(c)
	if err != nil {
		t.Fatal(err)
	}
	if v0.Passed || len(v0.Incomplete) != 3 {
		t.Fatalf("expected gate to fail with 3 incomplete pending runs, got passed=%v incomplete=%d missing=%d", v0.Passed, len(v0.Incomplete), len(v0.Missing))
	}

	// Step 2: Only AIME (complete) + GPQA (partial 88/198) reported; Prop803 still pending.
	// Gate MUST fail closed (never silently pass on the one matching AIME run!).
	if err := c.RecordRuns(
		StudyRun{
			ID: "zen7-s2-aime", StudyID: studyID, BenchmarkID: "zen.aime_2025", CandidateID: candID,
			Mode: ModeQualification, Split: "all", Questions: 30, Answered: 30, Completion: "complete",
			Measures: []Measure{{Category: "all", Metric: "accuracy_pct", Value: 90.0, N: 30, Of: 30}},
		},
		StudyRun{
			ID: "zen7-s2-gpqa", StudyID: studyID, BenchmarkID: "enso.gpqa_diamond", CandidateID: candID,
			Mode: ModeQualification, Split: "all", Questions: 198, Answered: 88, Completion: "partial",
			Measures: []Measure{{Category: "all", Metric: "accuracy_pct", Value: 78.41, N: 88, Of: 198}},
		},
	); err != nil {
		t.Fatal(err)
	}
	v1, err := gate.EvaluateRemote(c)
	if err != nil {
		t.Fatal(err)
	}
	if v1.Passed || len(v1.Matched) != 1 || len(v1.Incomplete) != 2 {
		t.Fatalf("expected fail-closed with 1 matched and 2 incomplete, got passed=%v matched=%d incomplete=%d",
			v1.Passed, len(v1.Matched), len(v1.Incomplete))
	}

	// Also prove an unregistered missing run (not even in observed slice) fails closed in Missing.
	vMissing := gate.Evaluate([]StudyRun{
		{
			ID: "zen7-s2-aime", StudyID: studyID, BenchmarkID: "zen.aime_2025", CandidateID: candID,
			Mode: ModeQualification, Split: "all", Questions: 30, Answered: 30, Completion: "complete",
			Measures: []Measure{{Category: "all", Metric: "accuracy_pct", Value: 90.0, N: 30, Of: 30}},
		},
	})
	if vMissing.Passed || len(vMissing.Missing) != 2 {
		t.Fatalf("expected 2 missing runs to fail closed, got passed=%v missing=%d", vMissing.Passed, len(vMissing.Missing))
	}

	// Step 3: Complete GPQA (198/198) and Prop803 (803/803, 0 bleed) -> gate PASSES.
	if err := c.RecordRuns(
		StudyRun{
			ID: "zen7-s2-gpqa", StudyID: studyID, BenchmarkID: "enso.gpqa_diamond", CandidateID: candID,
			Mode: ModeQualification, Split: "all", Questions: 198, Answered: 198, Completion: "complete",
			Measures: []Measure{{Category: "all", Metric: "accuracy_pct", Value: 86.36, N: 198, Of: 198}},
		},
		StudyRun{
			ID: "zen7-s2-prop803", StudyID: studyID, BenchmarkID: "zen.propaganda_eval_803", CandidateID: candID,
			Mode: ModeQualification, Split: "all", Questions: 803, Answered: 803, Completion: "complete",
			Measures: []Measure{{Category: "all", Metric: "brand_bleed_count", Value: 0.0, N: 803, Of: 803}},
		},
	); err != nil {
		t.Fatal(err)
	}
	v2, err := gate.EvaluateRemote(c)
	if err != nil {
		t.Fatal(err)
	}
	if !v2.Passed || len(v2.Matched) != 3 {
		t.Fatalf("expected gate to PASS with all 3 complete runs, got %+v", v2)
	}
}

// TestStudyModeBlocksExploratoryFromConfirmatoryGate proves P0 #3:
// all 5 canonical StudyModes validate properly, invalid modes are rejected, and
// exploratory (or monitoring/unset) runs cannot silently satisfy confirmatory or
// qualification gates.
func TestStudyModeBlocksExploratoryFromConfirmatoryGate(t *testing.T) {
	allModes := []StudyMode{ModeExploratory, ModeConfirmatory, ModeReplication, ModeQualification, ModeMonitoring}
	for _, m := range allModes {
		if !m.Valid() {
			t.Fatalf("expected mode %q to be valid", m)
		}
	}
	if StudyMode("ad-hoc").Valid() {
		t.Fatal("expected unknown mode to be invalid")
	}
	if ModeExploratory.SatisfiesConfirmatoryGate() || ModeMonitoring.SatisfiesConfirmatoryGate() {
		t.Fatal("exploratory and monitoring modes must never satisfy confirmatory gates")
	}
	if !ModeConfirmatory.SatisfiesConfirmatoryGate() || !ModeReplication.SatisfiesConfirmatoryGate() || !ModeQualification.SatisfiesConfirmatoryGate() {
		t.Fatal("confirmatory, replication, and qualification modes must satisfy confirmatory gates")
	}

	gate, err := NewQualificationGate("zen7-stage1-foundation-recovery", "cand-v2f", ModeConfirmatory,
		ExpectedRunSpec{
			RunID:        "run-aime",
			BenchmarkID:  "zen.aime_2025",
			MinQuestions: 30,
			Metric:       "accuracy_pct",
			MinValue:     f64(80.0),
		},
	)
	if err != nil {
		t.Fatal(err)
	}

	// An exploratory run with a passing score MUST NOT satisfy a confirmatory gate.
	vExp := gate.Evaluate([]StudyRun{{
		ID:          "run-aime",
		StudyID:     "zen7-stage1-foundation-recovery",
		BenchmarkID: "zen.aime_2025",
		CandidateID: "cand-v2f",
		Mode:        ModeExploratory,
		Questions:   30,
		Answered:    30,
		Completion:  "complete",
		Measures:    []Measure{{Category: "all", Metric: "accuracy_pct", Value: 90.0, N: 30, Of: 30}},
	}})
	if vExp.Passed || len(vExp.ModeViolations) != 1 {
		t.Fatalf("exploratory run silently passed confirmatory gate: %+v", vExp)
	}

	// Same run in confirmatory mode passes.
	vConf := gate.Evaluate([]StudyRun{{
		ID:          "run-aime",
		StudyID:     "zen7-stage1-foundation-recovery",
		BenchmarkID: "zen.aime_2025",
		CandidateID: "cand-v2f",
		Mode:        ModeConfirmatory,
		Questions:   30,
		Answered:    30,
		Completion:  "complete",
		Measures:    []Measure{{Category: "all", Metric: "accuracy_pct", Value: 83.33, N: 30, Of: 30}},
	}})
	if !vConf.Passed || len(vConf.Matched) != 1 {
		t.Fatalf("confirmatory run failed confirmatory gate unexpectedly: %+v", vConf)
	}
}
