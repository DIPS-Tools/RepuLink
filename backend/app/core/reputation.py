"""RepuLink global reputation engine (paper Sec. 2: Eq. 1-8, Algorithm 1).

Computes one discrete-time-slot update of the network-wide reputation vector R,
integrating the endorsement layer E (Eq. 1) and the interaction-feedback layer
T (Eq. 2-3) via forward propagation (Eq. 4-6), adjusted by the Backward
Endorsement Penalty/Reward Propagation accountability mechanisms (BEPP/BERP,
Eq. 7-8). Triggered once per rating or endorsement event -- see
crud.recompute_and_persist_reputation.

Adaptation notes (see plan): unlike the paper's batched time-slots, this engine
recomputes the *effective* endorsement weight fresh from the immutable raw
`Endorsement.confidence` each call (confidence x g(N_j) x r(P_j)), rather than
persistently mutating a stored value -- avoiding runaway compounding when
recomputes fire on every single rating.
"""
import math
import uuid
from collections import defaultdict

from sqlmodel import Session, select

# Numerical stabilizer (Eq. 1, 3, 6). Matches crud.TRUST_SCORE_C for consistency.
C = 0.0001

# Interaction-vs-endorsement weight in the forward propagation operator (Eq. 4/5).
# Paper's sensitivity sweep (Sec. 3.4) favors higher alpha across all four metrics.
ALPHA = 0.7

# Penalty/reward sensitivity (Eq. "endorsement penalty/reward signal").
# Ratings here are +/-5 (paper's datasets use +/-10), so these are scaled down
# from values that would suit a +/-10 range.
BETA = 0.05
LAMBDA_ = 0.05

# Backward-propagation hop discount and truncation bound (Eq. 7/8, "predefined
# maximum propagation bound K" alternative to convergence-threshold stopping).
GAMMA = 0.5
MAX_HOPS = 5

SparseMatrix = dict[uuid.UUID, dict[uuid.UUID, float]]
Vector = dict[uuid.UUID, float]


def _row_normalize(matrix: SparseMatrix, ids: list[uuid.UUID]) -> SparseMatrix:
    """Eq. 1 / Eq. 3 style row normalization: row_ij / (sum_k row_ik + c)."""
    normalized: SparseMatrix = {}
    for i in ids:
        row = matrix.get(i, {})
        total = sum(row.values())
        if not row:
            continue
        normalized[i] = {j: w / (total + C) for j, w in row.items()}
    return normalized


def _matvec(matrix: SparseMatrix, vec: Vector, ids: list[uuid.UUID]) -> Vector:
    """(M v)_i = sum_j M_ij * v_j -- used for backward propagation hops."""
    result: Vector = {i: 0.0 for i in ids}
    for i, row in matrix.items():
        total = 0.0
        for j, w in row.items():
            total += w * vec.get(j, 0.0)
        result[i] = total
    return result


def _matvec_transpose(matrix: SparseMatrix, vec: Vector, ids: list[uuid.UUID]) -> Vector:
    """(M^T v)_j = sum_k M_kj * v_k -- used for forward propagation (Eq. 4/5)."""
    result: Vector = {j: 0.0 for j in ids}
    for k, row in matrix.items():
        vk = vec.get(k, 0.0)
        if vk == 0.0:
            continue
        for j, w in row.items():
            result[j] += w * vk
    return result


def _backward_propagate(
    matrix: SparseMatrix, signal: Vector, ids: list[uuid.UUID]
) -> Vector:
    """Truncated geometric series sum_{k=1}^{K} gamma^k * M^k * signal (Eq. 7/8)."""
    total: Vector = {i: 0.0 for i in ids}
    current = dict(signal)
    for hop in range(1, MAX_HOPS + 1):
        current = _matvec(matrix, current, ids)
        weight = GAMMA**hop
        for i in ids:
            total[i] += weight * current.get(i, 0.0)
    return total


def _build_endorsement_matrix(session: Session, ids_set: set[uuid.UUID]) -> SparseMatrix:
    from app.models import Endorsement

    e_hat: SparseMatrix = defaultdict(dict)
    for endorsement in session.exec(select(Endorsement)).all():
        if endorsement.endorser_id in ids_set and endorsement.endorsed_id in ids_set:
            e_hat[endorsement.endorser_id][endorsement.endorsed_id] = endorsement.confidence
    return e_hat


def _build_feedback_matrices(
    session: Session, ids_set: set[uuid.UUID]
) -> tuple[SparseMatrix, SparseMatrix]:
    """Cumulative positive/negative feedback (p_ij, n_ij), Eq. 2, for every rater-ratee
    pair across the whole network (generalizes crud.get_trust_scores_for_user, which
    only builds this for a single viewer)."""
    from app.models import Interaction, Rating

    rows = session.exec(
        select(Rating, Interaction).join(Interaction, Rating.interaction_id == Interaction.id)
    ).all()

    p: SparseMatrix = defaultdict(dict)
    n: SparseMatrix = defaultdict(dict)
    for rating, interaction in rows:
        rater_id = rating.rater_id
        ratee_id = (
            interaction.target_id
            if interaction.initiator_id == rater_id
            else interaction.initiator_id
        )
        if rater_id not in ids_set or ratee_id not in ids_set:
            continue
        if rating.rating > 0:
            p[rater_id][ratee_id] = p[rater_id].get(ratee_id, 0.0) + rating.rating
        elif rating.rating < 0:
            n[rater_id][ratee_id] = n[rater_id].get(ratee_id, 0.0) + abs(rating.rating)
    return p, n


def recompute_all_reputations(session: Session) -> dict[uuid.UUID, float]:
    """One discrete time-slot update of the network-wide reputation vector R
    (Algorithm 1, lines 4-11). Returns {user_id: new_reputation_score}."""
    from app.models import ReputationHistory, User

    users = session.exec(select(User)).all()
    ids = [u.id for u in users]
    ids_set = set(ids)
    num_nodes = len(ids)
    if num_nodes == 0:
        return {}

    e_hat = _build_endorsement_matrix(session, ids_set)
    p, n = _build_feedback_matrices(session, ids_set)

    # Aggregated negative/positive feedback received by each node (Eq. "N_j", "P_j").
    negative_received: Vector = defaultdict(float)
    positive_received: Vector = defaultdict(float)
    for row in n.values():
        for ratee_id, val in row.items():
            negative_received[ratee_id] += val
    for row in p.values():
        for ratee_id, val in row.items():
            positive_received[ratee_id] += val

    g = {j: math.exp(-BETA * negative_received.get(j, 0.0)) for j in ids}
    r = {j: 2.0 - math.exp(-LAMBDA_ * positive_received.get(j, 0.0)) for j in ids}

    # Endorsement Updating (Algorithm 1 line 8), recomputed fresh from the raw
    # confidence each call -- see module docstring's adaptation note.
    e_hat_adjusted: SparseMatrix = {
        i: {j: w * g.get(j, 1.0) * r.get(j, 1.0) for j, w in row.items()}
        for i, row in e_hat.items()
    }
    endorsement_matrix = _row_normalize(e_hat_adjusted, ids)

    # Trustworthiness (Eq. 2) then normalized trustworthiness using only positive
    # values (Eq. 3).
    t_hat: SparseMatrix = {}
    for i in ids:
        p_row, n_row = p.get(i, {}), n.get(i, {})
        ratees = set(p_row) | set(n_row)
        if not ratees:
            continue
        t_hat[i] = {
            j: (p_row.get(j, 0.0) - n_row.get(j, 0.0))
            / (p_row.get(j, 0.0) + n_row.get(j, 0.0) + C)
            for j in ratees
        }
    t_positive: SparseMatrix = {
        i: {j: max(v, 0.0) for j, v in row.items()} for i, row in t_hat.items()
    }
    trust_matrix = _row_normalize(t_positive, ids)

    # Current reputation R^(t). Bootstrap uniformly (paper's R^(0)) only on the
    # very first-ever recompute, to avoid the degenerate all-zero fixed point.
    has_history = session.exec(select(ReputationHistory.id).limit(1)).first() is not None
    if has_history:
        current_reputation = {u.id: u.reputation_score for u in users}
    else:
        current_reputation = {user_id: 1.0 / num_nodes for user_id in ids}

    # Backward Endorsement Penalty/Reward Propagation (Eq. 7/8).
    penalty_signal = {j: 1.0 - g.get(j, 1.0) for j in ids}
    reward_signal = {j: r.get(j, 1.0) - 1.0 for j in ids}
    penalty = _backward_propagate(endorsement_matrix, penalty_signal, ids)
    reward = _backward_propagate(endorsement_matrix, reward_signal, ids)

    adjusted_reputation = {
        j: current_reputation.get(j, 0.0) - penalty.get(j, 0.0) + reward.get(j, 0.0)
        for j in ids
    }

    # Forward propagation, one step (Eq. 4/5).
    trust_flow = _matvec_transpose(trust_matrix, adjusted_reputation, ids)
    endorsement_flow = _matvec_transpose(endorsement_matrix, adjusted_reputation, ids)
    propagated_reputation = {
        j: ALPHA * trust_flow.get(j, 0.0) + (1 - ALPHA) * endorsement_flow.get(j, 0.0)
        for j in ids
    }

    # Project onto the non-negative l1 simplex (Eq. 6).
    positive_mass = sum(max(v, 0.0) for v in propagated_reputation.values())
    final_reputation = {
        j: max(propagated_reputation.get(j, 0.0), 0.0) / (positive_mass + C) for j in ids
    }
    return final_reputation
