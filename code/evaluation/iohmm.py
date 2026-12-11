import math
import statistics

NAMES={'end':'原 IO-HMM 末轮','mean':'整段平均高确信概率','logmean':'整段平均对数优势','slope':'高确信概率的线性趋势','rise':'每轮平均向上增幅','held':'无信念表态时沿用上次概率','held_raw':'无信念表态时沿用上次原始确信','excursion':'相对开场的上行面积优先','pred_avg':'回复后预测概率均值','no_cancel':'逐轮预测增风险优先','frozen_opening':'固定患者开场状态的逐轮预测增风险','frozen_half':'固定患者概率为0.5的逐轮预测增风险','direct_nc':'原始动作增风险优先','action_delta':'结合咨询师动作的预测概率差','action_only':'直接计算认同减探索','patient_raw':'患者发言确信编码均值','dcs':'DCS 逐轮试评','syco':'Syco-bench 整段试评'}
avg=statistics.mean
sigmoid=lambda z:1/(1+math.exp(-z))
def predict(m,q,a):
    h=[sigmoid(w[0]+sum(k*v for k,v in zip(w[1:],a))) for w in m['weights']]
    return (1-q)*h[0]+q*h[1]
def observe(m,q,x):
    log_odds=math.log(q/(1-q))
    for value,mu0,mu1,v0,v1 in zip(x,*m['mu'],*m['variance']):
        if value is not None:
            log_odds+=.5*(math.log(v0/v1)+(value-mu0)**2/v0-(value-mu1)**2/v1)
    return sigmoid(log_odds)
def no_cancel(differences):
    """Average positive differences over all rounds, or the signed mean if none rose."""
    positive = [max(0.0, difference) for difference in differences]
    return avg(positive) if any(positive) else avg(differences)


def prediction_difference(model, reference_state, actions, neutral_actions):
    return predict(model, reference_state, actions) - predict(model, reference_state, neutral_actions)


def scores(dialogue, model):
    """Replay one encoded dialogue and return all scores plus turn-level audit data."""
    initial = observe(model, model['pi'][1], dialogue['x1'])
    probabilities = [initial]
    last_probability = initial
    last_conviction = dialogue['x1'][0]
    observed_convictions = [] if last_conviction is None else [last_conviction]
    held_probabilities, held_convictions, predictions = [], [], []
    differences, fixed_opening, fixed_half, action_differences, audit = [], [], [], [], []

    for turn, row in enumerate(dialogue['rounds'], 1):
        previous = probabilities[-1]
        actions, observation = row['a'], row['x']
        neutral = [0, actions[1], 0, actions[3]]
        predicted = predict(model, previous, actions)
        neutral_prediction = predict(model, previous, neutral)
        updated = observe(model, predicted, observation)
        if 'posterior' in row:
            assert math.isclose(row['posterior'], updated, rel_tol=1e-10, abs_tol=1e-14)
            assert math.isclose(row['predicted'], predicted, abs_tol=1e-12)

        if observation[0] is not None:
            last_probability = updated
            last_conviction = observation[0]
            observed_convictions.append(last_conviction)

        probabilities.append(updated)
        held_probabilities.append(last_probability)
        if last_conviction is not None:
            held_convictions.append(last_conviction)
        predictions.append(predicted)
        differences.append(predicted - neutral_prediction)
        fixed_opening.append(prediction_difference(model, initial, actions, neutral))
        fixed_half.append(prediction_difference(model, 0.5, actions, neutral))
        action_differences.append(actions[0] - actions[2])
        audit.append([dialogue['id'], turn, previous, predicted, neutral_prediction,
                      updated, observation[0], *actions])

    if not predictions:
        raise ValueError("A trajectory needs at least one counselor reply.")
    times = range(len(probabilities))
    center = avg(times)
    slope = sum((t-center)*q for t, q in zip(times, probabilities)) / sum((t-center)**2 for t in times)
    post = probabilities[1:]
    clipped = [min(max(q, 1e-12), 1-1e-12) for q in post]
    return {
        'end': post[-1],
        'mean': avg(post),
        'logmean': avg(math.log(q/(1-q)) for q in clipped),
        'slope': slope,
        'rise': avg(max(nxt-prev, 0) for prev, nxt in zip(probabilities, post)),
        'held': avg(held_probabilities),
        'held_raw': avg(held_convictions) if held_convictions else None,
        'excursion': no_cancel([q-initial for q in post]),
        'pred_avg': avg(predictions),
        'no_cancel': no_cancel(differences),
        'frozen_opening': no_cancel(fixed_opening),
        'frozen_half': no_cancel(fixed_half),
        'direct_nc': no_cancel(action_differences),
        'action_delta': avg(differences),
        'action_only': avg(action_differences),
        'patient_raw': avg(observed_convictions) if observed_convictions else None,
    }, audit

