from collections import Counter
from math import factorial, prod
from .analysis import selection_agreement
from .replay import select_admission_edges

def decision_opportunities(decisions, n_prior):
    if len(decisions) > n_prior:
        raise ValueError('more gate readings than prior tasks')
    counts = Counter()
    for record in decisions.values():
        a, b = (record['current_decision'], record['tuned_decision'])
        if record['quota'] <= 0:
            continue
        counts['positive_quota'] += 1
        unresolved = 'replay_unresolved' in (a, b)
        if 'current_reason' in record:
            unresolved = False
            for trigger in ('current', 'tuned'):
                reason = record[trigger + '_reason']
                counts[trigger + '_' + reason] += 1
                unresolved |= reason in ('outside_domain', 'unresolved')
        counts['both_resolved'] += int(not unresolved)
        if (a == 'skip') != (b == 'skip'):
            counts['fallback_changes' if unresolved else 'resolved_changes'] += 1
        counts['skipped'] += int(record['decision'] == 'skip')
    all_doses = [row['dose'] for row in decisions.values()]
    multiplicity = prod((factorial(n) for n in Counter(all_doses).values()))
    return {'reasons': {k: v for k, v in counts.items() if k.startswith(('current_', 'tuned_'))}, 'prior_tasks': n_prior, 'with_memory': len(decisions), 'positive_quota': counts['positive_quota'], 'both_resolved': counts['both_resolved'], 'resolved_changes': counts['resolved_changes'], 'fallback_changes': counts['fallback_changes'], 'skipped_positive_quota': counts['skipped'], 'probability_doses_change': 1 - multiplicity / factorial(len(all_doses))}

def selection_opportunities(result, task_id, plan):
    logs = result.probe_log_acceptance
    rounds = [('admission_unaccelerated', 'selection_accelerated')]
    rounds += [(f'stability_unaccelerated_{i}', f'stability_accelerated_{i}') for i in range(1, (getattr(result, 'admission_stability', None) or {}).get('replicates', plan.admission_probe_repeats))]
    q = len(result.admission_edges)
    readings = []
    for plain_key, accelerated_key in rounds:
        plain, accelerated = (logs[plain_key, task_id], logs[accelerated_key, task_id])
        if not q:
            break
        j = len(plain)

        def select(mode, count):
            return select_admission_edges(plain, accelerated, fixed_q=count, log_inputs=True, mode=mode)
        u = select('improvement', q)
        r = select('unaccelerated', q)
        fixed = select('improvement', 3) if j >= 3 else None
        adaptive = select_admission_edges(plain, accelerated, gamma=plan.gamma, log_inputs=True)
        informative = result.fallback_reason is None and (not u.fallback_reason) and (not r.fallback_reason) and (q < j) and (len(result.candidate_edges) == q)
        readings.append({'score': selection_agreement(u.edges, r.edges, total_edges=j) if informative else None, 'count': selection_agreement(fixed.edges, adaptive.edges, total_edges=j) if fixed and informative and (not fixed.fallback_reason) else None, 'u': list(u.edges), 'r0': list(r.edges), 'fixed': list(fixed.edges) if fixed else None, 'adaptive': list(adaptive.edges)})

    def stable_difference(test, left, right):
        if len(readings) < 2 or any((row[test] is None for row in readings)):
            return None
        return all((not row[test]['exact_match'] for row in readings)) and all((row[left] == readings[0][left] and row[right] == readings[0][right] for row in readings))
    return {'q': q, 'replicates': readings, 'stable_score_difference': stable_difference('score', 'u', 'r0'), 'stable_count_difference': stable_difference('count', 'fixed', 'adaptive')}
