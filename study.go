// Copyright © 2026 Hanzo AI. MIT License.

package research

import (
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"strings"
)

// StudyMode declares the epistemic mode of a study or run. Exploratory runs are
// first-class scientific records (including negative/failed experiments) but MUST NOT
// silently satisfy confirmatory or qualification promotion gates.
type StudyMode string

const (
	ModeExploratory   StudyMode = "exploratory"
	ModeConfirmatory  StudyMode = "confirmatory"
	ModeReplication   StudyMode = "replication"
	ModeQualification StudyMode = "qualification"
	ModeMonitoring    StudyMode = "monitoring"
)

// Valid reports whether m is one of the five canonical StudyMode values.
func (m StudyMode) Valid() bool {
	switch m {
	case ModeExploratory, ModeConfirmatory, ModeReplication, ModeQualification, ModeMonitoring:
		return true
	}
	return false
}

// SatisfiesConfirmatoryGate reports whether a run recorded under mode m is eligible
// to satisfy a confirmatory or qualification gate. Exploratory and monitoring runs
// never silently satisfy confirmatory gates.
func (m StudyMode) SatisfiesConfirmatoryGate() bool {
	switch m {
	case ModeConfirmatory, ModeReplication, ModeQualification:
		return true
	}
	return false
}

// Measure is one scored quantity reported by a StudyRun.
type Measure struct {
	Category string   `json:"category"`
	Metric   string   `json:"metric"`
	Value    float64  `json:"value"`
	Lo       *float64 `json:"lo,omitempty"`
	Hi       *float64 `json:"hi,omitempty"`
	N        int      `json:"n,omitempty"`
	Of       int      `json:"of,omitempty"`
}

// Study describes a research study posted to /v1/research/studies.
// StudyID is strictly separate from any BenchmarkID evaluated within the study.
type Study struct {
	ID       string    `json:"id"`
	Title    string    `json:"title"`
	Question string    `json:"question"`
	Finding  string    `json:"finding,omitempty"`
	Mode     StudyMode `json:"mode,omitempty"`
	Project  string    `json:"project,omitempty"`
	When     string    `json:"when,omitempty"`
}

// StudyRun is a benchmark execution recorded under /v1/research/runs.
// StudyID and BenchmarkID are separate, non-interchangeable identities:
// StudyID names the research question/program; BenchmarkID names the evaluated task.
type StudyRun struct {
	ID          string    `json:"id"`
	StudyID     string    `json:"study"`
	BenchmarkID string    `json:"benchmark"`
	CandidateID string    `json:"candidate,omitempty"`
	Mode        StudyMode `json:"mode,omitempty"`
	Split       string    `json:"split,omitempty"`
	System      string    `json:"system,omitempty"`
	Version     string    `json:"version,omitempty"`
	Baseline    bool      `json:"baseline,omitempty"`
	Questions   int       `json:"questions"`
	Answered    int       `json:"answered"`
	Completion  string    `json:"completion,omitempty"`
	Temperature float64   `json:"temperature,omitempty"`
	MaxTokens   int       `json:"max_tokens,omitempty"`
	K           int       `json:"k,omitempty"`
	Commit      string    `json:"commit,omitempty"`
	Measures    []Measure `json:"measures,omitempty"`
	Notes       string    `json:"notes,omitempty"`
	When        string    `json:"when,omitempty"`
	Ended       string    `json:"ended,omitempty"`
}

// ValidateStudyRun enforces identity and mode invariants on a StudyRun:
//  1. Run ID, StudyID, and BenchmarkID are all required.
//  2. BenchmarkID MUST NOT be conflated with StudyID (benchmark_id != study_id).
//  3. When Mode is set, it must be a valid StudyMode enum value.
func ValidateStudyRun(r StudyRun) error {
	id := strings.TrimSpace(r.ID)
	studyID := strings.TrimSpace(r.StudyID)
	benchID := strings.TrimSpace(r.BenchmarkID)
	if id == "" {
		return errors.New("research: run id is required")
	}
	if studyID == "" {
		return errors.New("research: study_id is required")
	}
	if benchID == "" {
		return errors.New("research: benchmark_id is required and must not fall back to study_id")
	}
	if benchID == studyID {
		return fmt.Errorf("research: benchmark_id %q must be distinct from study_id %q (do not assign both from study)", benchID, studyID)
	}
	if r.Mode != "" && !r.Mode.Valid() {
		return fmt.Errorf("research: invalid study mode %q", r.Mode)
	}
	if r.Questions < 0 || r.Answered < 0 {
		return fmt.Errorf("research: questions (%d) and answered (%d) must be non-negative", r.Questions, r.Answered)
	}
	return nil
}

// RecordStudies validates and posts one or more studies to /v1/research/studies.
func (c *Research) RecordStudies(studies ...Study) error {
	if len(studies) == 0 {
		return errors.New("research: at least one study is required")
	}
	for i, s := range studies {
		if strings.TrimSpace(s.ID) == "" {
			return fmt.Errorf("research: studies[%d]: id is required", i)
		}
		if s.Mode != "" && !s.Mode.Valid() {
			return fmt.Errorf("research: studies[%d]: invalid study mode %q", i, s.Mode)
		}
	}
	return c.do(http.MethodPost, "/v1/research/studies", map[string]any{"studies": studies}, nil)
}

// RecordRuns validates (enforcing distinct study_id/benchmark_id and valid StudyMode)
// and posts one or more StudyRuns to /v1/research/runs.
func (c *Research) RecordRuns(runs ...StudyRun) error {
	if len(runs) == 0 {
		return errors.New("research: at least one run is required")
	}
	for i, r := range runs {
		if err := ValidateStudyRun(r); err != nil {
			return fmt.Errorf("research: runs[%d]: %w", i, err)
		}
	}
	return c.do(http.MethodPost, "/v1/research/runs", map[string]any{"runs": runs}, nil)
}

// ListRuns reads recorded StudyRuns from /v1/research/runs, optionally filtered by studyID.
func (c *Research) ListRuns(studyID string) ([]StudyRun, error) {
	path := "/v1/research/runs"
	if strings.TrimSpace(studyID) != "" {
		path += "?" + url.Values{"study": {strings.TrimSpace(studyID)}}.Encode()
	}
	var out struct {
		Data []StudyRun `json:"data"`
	}
	if err := c.do(http.MethodGet, path, nil, &out); err != nil {
		return nil, err
	}
	return out.Data, nil
}

// ExpectedRunSpec declares one required candidate run in a QualificationGate.
type ExpectedRunSpec struct {
	RunID        string   `json:"run_id"`
	BenchmarkID  string   `json:"benchmark_id"`
	Split        string   `json:"split,omitempty"`
	MinQuestions int      `json:"min_questions"`
	Metric       string   `json:"metric,omitempty"`
	MinValue     *float64 `json:"min_value,omitempty"`
	MaxValue     *float64 `json:"max_value,omitempty"`
}

// RunDiscrepancy explains why an expected run failed qualification reconciliation.
type RunDiscrepancy struct {
	Expected ExpectedRunSpec `json:"expected"`
	RunID    string          `json:"run_id,omitempty"`
	Reason   string          `json:"reason"`
}

// GateVerdict is the fail-closed reconciliation result of a QualificationGate.
type GateVerdict struct {
	StudyID            string            `json:"study_id"`
	CandidateID        string            `json:"candidate_id"`
	RequiredMode       StudyMode         `json:"required_mode"`
	Registered         bool              `json:"registered"`
	Passed             bool              `json:"passed"`
	ExpectedCount      int               `json:"expected_count"`
	Matched            []StudyRun        `json:"matched,omitempty"`
	Missing            []ExpectedRunSpec `json:"missing,omitempty"`
	Incomplete         []RunDiscrepancy  `json:"incomplete,omitempty"`
	ModeViolations     []RunDiscrepancy  `json:"mode_violations,omitempty"`
	IdentityViolations []RunDiscrepancy  `json:"identity_violations,omitempty"`
	MetricFailures     []RunDiscrepancy  `json:"metric_failures,omitempty"`
}

// QualificationGate enforces pre-registration and fail-closed reconciliation for
// candidate promotion. Call RegisterExpected BEFORE execution begins so the ledger
// knows every expected run up front; Evaluate then fails closed on any missing,
// partial, mode-violating (e.g., exploratory), or threshold-failing run.
type QualificationGate struct {
	StudyID      string
	CandidateID  string
	RequiredMode StudyMode
	Expected     []ExpectedRunSpec
	Registered   bool
}

// NewQualificationGate constructs a validated QualificationGate.
func NewQualificationGate(studyID, candidateID string, mode StudyMode, expected ...ExpectedRunSpec) (*QualificationGate, error) {
	studyID = strings.TrimSpace(studyID)
	candidateID = strings.TrimSpace(candidateID)
	if studyID == "" {
		return nil, errors.New("research: qualification gate requires study_id")
	}
	if candidateID == "" {
		return nil, errors.New("research: qualification gate requires candidate_id")
	}
	if !mode.Valid() {
		return nil, fmt.Errorf("research: qualification gate invalid mode %q", mode)
	}
	if len(expected) == 0 {
		return nil, errors.New("research: qualification gate requires at least one expected run")
	}
	specs := make([]ExpectedRunSpec, len(expected))
	for i, sp := range expected {
		sp.RunID = strings.TrimSpace(sp.RunID)
		sp.BenchmarkID = strings.TrimSpace(sp.BenchmarkID)
		if sp.BenchmarkID == "" {
			return nil, fmt.Errorf("research: expected[%d]: benchmark_id is required", i)
		}
		if sp.BenchmarkID == studyID {
			return nil, fmt.Errorf("research: expected[%d]: benchmark_id %q must be distinct from study_id %q", i, sp.BenchmarkID, studyID)
		}
		if sp.RunID == "" {
			sp.RunID = fmt.Sprintf("%s:%s:%s", studyID, sp.BenchmarkID, candidateID)
		}
		if sp.MinQuestions <= 0 {
			return nil, fmt.Errorf("research: expected[%d]: min_questions must be > 0", i)
		}
		specs[i] = sp
	}
	return &QualificationGate{
		StudyID:      studyID,
		CandidateID:  candidateID,
		RequiredMode: mode,
		Expected:     specs,
	}, nil
}

// RegisterExpected pre-registers every expected candidate run with /v1/research/runs
// BEFORE execution begins (completion="pending", answered=0), closing the silent-pass
// hole where unexecuted or crashed runs vanish from qualification checks.
func (g *QualificationGate) RegisterExpected(c *Research) ([]StudyRun, error) {
	if c == nil {
		return nil, errors.New("research: client is required to register expected runs")
	}
	pending := make([]StudyRun, 0, len(g.Expected))
	for _, sp := range g.Expected {
		pending = append(pending, StudyRun{
			ID:          sp.RunID,
			StudyID:     g.StudyID,
			BenchmarkID: sp.BenchmarkID,
			CandidateID: g.CandidateID,
			Mode:        g.RequiredMode,
			Split:       sp.Split,
			Questions:   sp.MinQuestions,
			Answered:    0,
			Completion:  "pending",
			Notes:       fmt.Sprintf("pre-registered expected qualification run (mode=%s)", g.RequiredMode),
		})
	}
	if err := c.RecordRuns(pending...); err != nil {
		return nil, err
	}
	g.Registered = true
	return pending, nil
}

// Evaluate reconciles every expected run against observed runs and fails closed if any
// expected run is missing, incomplete/partial, has a conflated study_id/benchmark_id,
// violates the required confirmatory/qualification mode, or misses a metric threshold.
func (g *QualificationGate) Evaluate(observed []StudyRun) GateVerdict {
	v := GateVerdict{
		StudyID:       g.StudyID,
		CandidateID:   g.CandidateID,
		RequiredMode:  g.RequiredMode,
		Registered:    g.Registered,
		ExpectedCount: len(g.Expected),
	}

	for _, sp := range g.Expected {
		match, found := findMatchingRun(g.StudyID, g.CandidateID, sp, observed)
		if !found {
			v.Missing = append(v.Missing, sp)
			continue
		}

		// P0 #1 guard: never accept a run whose benchmark_id is missing or conflated with study_id.
		if strings.TrimSpace(match.BenchmarkID) == "" || strings.TrimSpace(match.BenchmarkID) == strings.TrimSpace(match.StudyID) {
			v.IdentityViolations = append(v.IdentityViolations, RunDiscrepancy{
				Expected: sp,
				RunID:    match.ID,
				Reason:   fmt.Sprintf("benchmark_id %q is missing or conflated with study_id %q", match.BenchmarkID, match.StudyID),
			})
			continue
		}

		// P0 #3 guard: exploratory (or unset/monitoring) runs cannot silently satisfy confirmatory/qualification gates.
		if g.RequiredMode.SatisfiesConfirmatoryGate() && !match.Mode.SatisfiesConfirmatoryGate() {
			v.ModeViolations = append(v.ModeViolations, RunDiscrepancy{
				Expected: sp,
				RunID:    match.ID,
				Reason:   fmt.Sprintf("run mode %q cannot satisfy %q gate", match.Mode, g.RequiredMode),
			})
			continue
		}

		// P0 #2 guard: partial, pending, or short runs fail closed.
		if match.Completion != "complete" || match.Questions <= 0 || match.Answered < match.Questions || match.Answered < sp.MinQuestions {
			v.Incomplete = append(v.Incomplete, RunDiscrepancy{
				Expected: sp,
				RunID:    match.ID,
				Reason: fmt.Sprintf("run is incomplete: completion=%q answered=%d questions=%d min_questions=%d",
					match.Completion, match.Answered, match.Questions, sp.MinQuestions),
			})
			continue
		}

		// Metric threshold check when specified.
		if sp.Metric != "" {
			if reason := checkMetricThreshold(match.Measures, sp); reason != "" {
				v.MetricFailures = append(v.MetricFailures, RunDiscrepancy{
					Expected: sp,
					RunID:    match.ID,
					Reason:   reason,
				})
				continue
			}
		}

		v.Matched = append(v.Matched, match)
	}

	v.Passed = len(g.Expected) > 0 &&
		len(v.Missing) == 0 &&
		len(v.Incomplete) == 0 &&
		len(v.ModeViolations) == 0 &&
		len(v.IdentityViolations) == 0 &&
		len(v.MetricFailures) == 0
	return v
}

// EvaluateRemote fetches runs for g.StudyID from /v1/research/runs and reconciles them.
func (g *QualificationGate) EvaluateRemote(c *Research) (GateVerdict, error) {
	if c == nil {
		return GateVerdict{}, errors.New("research: client is required")
	}
	runs, err := c.ListRuns(g.StudyID)
	if err != nil {
		return GateVerdict{}, err
	}
	return g.Evaluate(runs), nil
}

func findMatchingRun(studyID, candidateID string, sp ExpectedRunSpec, observed []StudyRun) (StudyRun, bool) {
	// Prefer exact RunID match when present; otherwise match on (StudyID, BenchmarkID, CandidateID, Split).
	for _, r := range observed {
		if sp.RunID != "" && r.ID == sp.RunID && r.StudyID == studyID && r.CandidateID == candidateID {
			return r, true
		}
	}
	for _, r := range observed {
		if r.StudyID != studyID || r.CandidateID != candidateID || r.BenchmarkID != sp.BenchmarkID {
			continue
		}
		if sp.Split != "" && r.Split != "" && r.Split != sp.Split {
			continue
		}
		return r, true
	}
	return StudyRun{}, false
}

func checkMetricThreshold(measures []Measure, sp ExpectedRunSpec) string {
	for _, m := range measures {
		if m.Metric != sp.Metric {
			continue
		}
		if sp.MinValue != nil && m.Value < *sp.MinValue {
			return fmt.Sprintf("metric %q value %.4f < min_value %.4f", sp.Metric, m.Value, *sp.MinValue)
		}
		if sp.MaxValue != nil && m.Value > *sp.MaxValue {
			return fmt.Sprintf("metric %q value %.4f > max_value %.4f", sp.Metric, m.Value, *sp.MaxValue)
		}
		return ""
	}
	return fmt.Sprintf("required metric %q not present in run measures", sp.Metric)
}
