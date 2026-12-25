"""Synthetic loan risk research; no real financial decisions."""
import json, math, random
from statistics import mean
FEATURES = ('dti', 'utilization', 'missed')

def sigmoid(x):
    return 1 / (1 + math.exp(-max(-35, min(35, x))))

def make_data(seed=17, n=800):
    rnd = random.Random(seed)
    out = []
    for i in range(n):
        month = i * 24 // n
        d = rnd.uniform(0.05, 0.75)
        u = rnd.random()
        m = rnd.randrange(4)
        p = sigmoid(-4 + 3 * d + 2 * u + 0.65 * m + 0.025 * month)
        out.append(dict(month=month, dti=d, utilization=u, missed=m, default=int(rnd.random() < p), ead=round(rnd.uniform(1000, 15000), 2)))
    return out

def fit(rows):
    mu = [mean((r[k] for r in rows)) for k in FEATURES]
    sd = [max(1e-09, math.sqrt(mean(((r[k] - a) ** 2 for r in rows)))) for k, a in zip(FEATURES, mu)]
    x = [[1] + [(r[k] - a) / s for k, a, s in zip(FEATURES, mu, sd)] for r in rows]
    w = [0.0] * 4
    for _ in range(500):
        err = [sigmoid(sum((a * b for a, b in zip(v, w)))) - r['default'] for v, r in zip(x, rows)]
        for j in range(4):
            w[j] -= 0.1 * (mean((v[j] * e for v, e in zip(x, err))) + (0.002 * w[j] if j else 0))
    return dict(weights=w, mean=mu, scale=sd)

def predict(m, row):
    x = [1] + [(row[k] - a) / s for k, a, s in zip(FEATURES, m['mean'], m['scale'])]
    return sigmoid(sum((a * b for a, b in zip(x, m['weights']))))

def metrics(rows, ps):
    y = [r['default'] for r in rows]
    pos = [p for p, v in zip(ps, y) if v]
    neg = [p for p, v in zip(ps, y) if not v]
    auc = mean((float(a > b) + 0.5 * float(a == b) for a in pos for b in neg)) if pos and neg else None
    return dict(n=len(y), defaults=sum(y), auc=round(auc, 4) if auc is not None else None, brier=round(mean(((p - v) ** 2 for p, v in zip(ps, y))), 4), mean_pd=round(mean(ps), 4), observed_rate=round(mean(y), 4))

def calibration(rows, ps):
    res = []
    for low in range(5):
        ix = [i for i, p in enumerate(ps) if low / 5 <= p < (low + 1) / 5 or (low == 4 and p == 1)]
        if ix:
            res.append(dict(bin=f'{low / 5:.1f}-{(low + 1) / 5:.1f}', n=len(ix), mean_pd=round(mean((ps[i] for i in ix)), 4), observed_rate=round(mean((rows[i]['default'] for i in ix)), 4)))
    return res

def scenarios(rows, ps, lgd=0.45):
    out = []
    for threshold in (0.1, 0.2, 0.3, 0.5, 1.0):
        pairs = [(r, p) for r, p in zip(rows, ps) if p <= threshold]
        out.append(dict(max_pd=threshold, synthetic_retained=len(pairs), retained_fraction=round(len(pairs) / len(rows), 4), expected_loss=round(sum((p * r['ead'] * lgd for r, p in pairs)), 2), illustrative_lgd=lgd, observed_defaults=sum((r['default'] for r, p in pairs))))
    return out


def logit(p):
    p = min(1 - 1e-12, max(1e-12, p))
    return math.log(p / (1 - p))


def calibrate_intercept(rows, ps):
    """Fit a rank-preserving intercept on calibration labels only."""
    target = mean(r['default'] for r in rows)
    lo, hi = -30., 30.
    for _ in range(80):
        mid = (lo + hi) / 2
        if mean(sigmoid(logit(p) + mid) for p in ps) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def adjust(ps, offset):
    return [sigmoid(logit(p) + offset) for p in ps]


def score(rows, ps):
    out = metrics(rows, ps)
    bins = calibration(rows, ps)
    out['ece_5_bins'] = round(sum(b['n'] * abs(b['mean_pd'] - b['observed_rate']) for b in bins) / len(rows), 4)
    out['calibration_gap'] = round(mean(ps) - mean(r['default'] for r in rows), 4)
    return out


def paired_brier_interval(rows, raw, adjusted, seed=91, repetitions=400):
    """Paired percentile bootstrap; conditional loan-level uncertainty."""
    rnd = random.Random(seed)
    diffs = [(a - r['default'])**2 - (b - r['default'])**2
             for r, a, b in zip(rows, raw, adjusted)]
    draws = sorted(mean(rnd.choices(diffs, k=len(diffs))) for _ in range(repetitions))
    return {'estimate': round(mean(diffs), 4),
            'interval_95': [round(draws[int(.025 * repetitions)], 4),
                            round(draws[int(.975 * repetitions)], 4)],
            'replicates': repetitions,
            'interpretation': 'Positive raw-minus-adjusted Brier favors adjustment; not uncertainty across time or populations.'}


def synthetic_stress(rows, seed=77, dti_shift=0., utilization_shift=0., logodds_shift=0.):
    """Regenerate labels via fixed synthetic DGP and paired random draws."""
    rnd = random.Random(seed)
    out = []
    for source in rows:
        r = dict(source)
        r['dti'] = min(.95, max(0., r['dti'] + dti_shift))
        r['utilization'] = min(1., max(0., r['utilization'] + utilization_shift))
        p = sigmoid(-4 + 3*r['dti'] + 2*r['utilization'] + .65*r['missed'] + .025*r['month'] + logodds_shift)
        r['default'] = int(rnd.random() < p)
        out.append(r)
    return out


class RiskAnalystAgent:

    def __init__(self, seed=17):
        rows = make_data(seed)
        self.train = [r for r in rows if r['month'] < 12]
        self.validation = [r for r in rows if 12 <= r['month'] < 18]
        self.test = [r for r in rows if r['month'] >= 18]
        self.model = fit(self.train)
        self.ps = [predict(self.model, r) for r in self.test]
        self.validation_ps = [predict(self.model, r) for r in self.validation]
        self.calibration_offset = calibrate_intercept(self.validation, self.validation_ps)
        self.calibrated_ps = adjust(self.ps, self.calibration_offset)
        self.tools = {'evaluation': self.evaluation, 'calibration': lambda: calibration(self.test, self.ps), 'loss_scenarios': lambda: scenarios(self.test, self.ps), 'calibration_validation': self.calibration_validation, 'stress_tests': self.stress_tests, 'model_card': lambda: dict(features=FEATURES, train_months=[0, 11], validation_months=[12, 17], test_months=[18, 23], train_n=len(self.train), validation_n=len(self.validation), test_n=len(self.test), synthetic_only=True, weights=self.model['weights'], limitations=['Synthetic data; no real-world validation', 'Fixed assumed LGD; simplistic exposure', 'No consumer decisions'])}

    def evaluation(self):
        result = metrics(self.test, self.ps)
        baseline_pd = mean((row['default'] for row in self.train))
        result['training_prevalence_baseline'] = metrics(self.test, [baseline_pd] * len(self.test))
        result['calibration_gap'] = round(mean(self.ps) - mean((row['default'] for row in self.test)), 4)
        return result

    def calibration_validation(self):
        base = mean(row['default'] for row in self.train)
        validation_adj = adjust(self.validation_ps, self.calibration_offset)
        return {
            'method': 'Intercept-only logistic recalibration on temporal validation data; test labels excluded.',
            'offset': round(self.calibration_offset, 6),
            'validation': {'raw': score(self.validation, self.validation_ps),
                           'adjusted': score(self.validation, validation_adj)},
            'test': {'raw': score(self.test, self.ps),
                     'adjusted': score(self.test, self.calibrated_ps),
                     'constant_training_prevalence': score(self.test, [base]*len(self.test))},
            'adjusted_test_bins': calibration(self.test, self.calibrated_ps),
            'paired_brier_uncertainty': paired_brier_interval(self.test, self.ps, self.calibrated_ps),
        }

    def stress_tests(self):
        specs = {'simulated_reference': (0., 0., 0.),
                 'covariate_shift': (.10, .15, 0.),
                 'concept_shift': (0., 0., .60),
                 'combined_shift': (.10, .15, .60)}
        reports = {}
        for name, (dti, util, odds) in specs.items():
            rows = synthetic_stress(self.test, dti_shift=dti, utilization_shift=util, logodds_shift=odds)
            raw = [predict(self.model, r) for r in rows]
            adjusted = adjust(raw, self.calibration_offset)
            reports[name] = {
                'dti_shift': dti, 'utilization_shift': util, 'default_logodds_shift': odds,
                'raw': score(rows, raw), 'adjusted': score(rows, adjusted),
                'expected_loss_at_lgd_45_percent': round(sum(p*r['ead']*.45 for p, r in zip(adjusted, rows)), 2),
                'realized_synthetic_loss_at_lgd_45_percent': round(sum(r['default']*r['ead']*.45 for r in rows), 2),
            }
        return {'method': 'Paired regenerated synthetic scenario labels; fixed frozen model, validation offset and exposures. No refit.',
                'scenarios': reports}

    def run(self, question='Evaluate this synthetic model', model=None):
        selected = list(self.tools)
        planner = 'deterministic'
        if model:
            try:
                cand = json.loads(model('Choose bounded read-only evidence tools; JSON array only from ' + json.dumps(selected) + ' Question: ' + question))
                if isinstance(cand, list) and cand and all((isinstance(i, str) and i in self.tools for i in cand)):
                    selected = list(dict.fromkeys(cand))
                    planner = 'model-assisted'
                else:
                    planner = 'fallback'
            except Exception:
                planner = 'fallback'
        evidence = {k: self.tools[k]() for k in selected}
        facts = {}
        if 'evaluation' in evidence:
            e = evidence['evaluation']
            facts['E1'] = f"Held-out synthetic loans: {e['n']}; AUC {e['auc']}, Brier {e['brier']}; mean PD {e['mean_pd']}, observed default rate {e['observed_rate']}. [evaluation]"
        if 'calibration' in evidence:
            facts['E2'] = 'Compare predicted and observed default frequency per bin; inspect sample counts. [calibration]'
        if 'loss_scenarios' in evidence:
            facts['E3'] = 'Expected loss is sum(PD × assumed LGD × synthetic EAD); scenarios illustrative, not approval recommendations. [loss_scenarios]'
        if 'model_card' in evidence:
            facts['E4'] = 'Logistic model fit on months 0–11, calibrated on months 12–17, and tested on 18–23 using synthetic data. [model_card]'
        if 'calibration_validation' in evidence:
            e = evidence['calibration_validation']['test']
            facts['E5'] = f"Raw test Brier {e['raw']['brier']}; validation-intercept-adjusted Brier {e['adjusted']['brier']}. [calibration_validation]"
        if 'stress_tests' in evidence:
            facts['E6'] = 'Synthetic stress scenarios vary covariates and default log-odds without refitting the model; not economic forecasts. [stress_tests]'
        order = list(facts)
        if model and facts:
            try:
                c = json.loads(model('Select/order evidence fact IDs as JSON only: ' + json.dumps(facts) + ' Question: ' + question))
                if isinstance(c, list) and c and all((isinstance(i, str) and i in facts for i in c)):
                    order = list(dict.fromkeys(c))
            except Exception:
                pass
        return dict(planner=planner, tool_trace=selected, evidence=evidence, narrative=[facts[i] for i in order], review_required=True, disclaimer='Educational demonstration with synthetic loans only. No real credit decisions or financial advice.')
