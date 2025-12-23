import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]  
DATA = BASE / "data"

ble_df  = pd.read_csv(DATA / "test_20251223_012050_ble_N1000_C1.csv")
wifi_df = pd.read_csv(DATA / "test_20251222_224029_wifi_N1000_C1.csv")

print("=== 데이터 패턴 분석 ===")
print(f"BLE: Temp {ble_df['Temp'].min():.1f}~{ble_df['Temp'].max():.1f}°C, "
      f"TPS {ble_df['TPS'].min():.1f}~{ble_df['TPS'].max():.1f}, "
      f"E2E {ble_df['E2E_ms'].min():.0f}~{ble_df['E2E_ms'].max():.0f}ms")
print(f"Wi-Fi: Temp {wifi_df['Temp'].min():.1f}~{wifi_df['Temp'].max():.1f}°C, "
      f"TPS {wifi_df['TPS'].min():.1f}~{wifi_df['TPS'].max():.1f}, "
      f"E2E {wifi_df['E2E_ms'].min():.0f}~{wifi_df['E2E_ms'].max():.0f}ms")

# ================================================================
# 2) RNG 분리
# ================================================================
env_rng = np.random.default_rng(42)
noise_rng = np.random.default_rng(43)
ts_rng = np.random.default_rng(44)

# ================================================================
# 3) 시뮬 파라미터
# ================================================================
STEPS = 500

# Switch cost 모델
WIFI_HOLD_COST = 0.02
SWITCH_ON_COST = 0.10
TAIL_STEPS = 20
TAIL_COST = 0.02

# Guardrail
EMERGENCY_TEMP = 0.9  # thermal critical이면 Local 강제

# ================================================================
# 4) 현실적 환경 클래스
# ================================================================
class RealisticEnvironment:
    """
    실제 데이터 패턴 기반 환경:
    - 온도: 시간에 따라 점진적 상승 (누적 발열)
    - 네트워크: 랜덤 spike + gradual 변화
    - 요청 타입: 대부분 텍스트, 가끔 큰 요청
    """
    def __init__(self, rng):
        self.step = 0
        self.rng = rng

        # 누적 상태
        self.cumulative_heat = 0.0
        self.last_action = -1
        self.consecutive_wifi = 0
        self.consecutive_local = 0

        # 네트워크 상태 (AP 혼잡 시뮬)
        self.network_state = 'good'  # good, congested, bad
        self.network_timer = 0

    def get_context(self):
        """
        Context 벡터: [bias, temp_norm, net_quality, request_size, battery_norm]
        모두 0~1 정규화
        """
        self.step += 1

        # --- 1) 온도: 점진적 상승 + 액션에 따른 발열 ---
        # 실제 데이터: 31.5 -> 35.9 (BLE 200iter), 31.9 -> 36.8 (Wi-Fi 200iter)
        # 더 현실적인 발열/냉각 밸런싱

        if self.last_action == 0:  # Local: 발열 높음
            self.cumulative_heat += 0.015
        elif self.last_action == 1:  # Wi-Fi: 중간 발열
            self.cumulative_heat += 0.008
            self.consecutive_wifi += 1
        elif self.last_action == 2:  # BLE: 낮은 발열
            self.cumulative_heat += 0.005
            self.consecutive_wifi = 0
        else:  # 초기 상태
            self.cumulative_heat += 0.01

        # 냉각 - 발열과 균형을 맞춤
        cooling_rate = 0.008
        self.cumulative_heat = max(0, self.cumulative_heat - cooling_rate)

        # 온도 정규화 (31~37도 -> 0~1)
        # 더 천천히 상승하도록 조정
        raw_temp = 31 + self.cumulative_heat * 4  # 6 -> 4로 줄임
        raw_temp = min(37, raw_temp)
        temp_norm = (raw_temp - 31) / 6.0
        temp_norm = np.clip(temp_norm + self.rng.normal(0, 0.02), 0, 1)

        # --- 2) 네트워크: 상태 전이 + spike ---
        # 상태 전이 (마르코프) - 더 자주 변화하도록
        if self.network_timer > 0:
            self.network_timer -= 1
        else:
            transition = self.rng.random()
            if self.network_state == 'good':
                if transition < 0.12:  # 12% 확률로 혼잡
                    self.network_state = 'congested'
                    self.network_timer = self.rng.integers(15, 40)
                elif transition < 0.15:  # 3% 확률로 불량
                    self.network_state = 'bad'
                    self.network_timer = self.rng.integers(10, 25)
            elif self.network_state == 'congested':
                if transition < 0.25:  # 25% 확률로 복구
                    self.network_state = 'good'
                elif transition < 0.35:  # 10% 확률로 악화
                    self.network_state = 'bad'
                    self.network_timer = self.rng.integers(10, 20)
            else:  # bad
                if transition < 0.35:  # 35% 확률로 복구
                    self.network_state = 'congested'
                    self.network_timer = self.rng.integers(10, 25)

        # 네트워크 품질 (0=좋음, 1=나쁨)
        if self.network_state == 'good':
            net_quality = 0.1 + self.rng.normal(0, 0.05)
        elif self.network_state == 'congested':
            net_quality = 0.5 + self.rng.normal(0, 0.1)
        else:  # bad
            net_quality = 0.85 + self.rng.normal(0, 0.05)
        net_quality = np.clip(net_quality, 0, 1)

        # 가끔 갑작스러운 spike (지하철 진입 등)
        if self.rng.random() < 0.03:  # 3% 확률
            net_quality = min(1.0, net_quality + 0.4)

        # --- 3) 요청 크기: 대부분 작음, 가끔 큼 ---
        if self.rng.random() < 0.1:  # 10% 확률로 큰 요청
            request_size = 0.7 + self.rng.random() * 0.3  # 0.7~1.0
        else:
            request_size = 0.1 + self.rng.random() * 0.2  # 0.1~0.3

        # --- 4) 배터리: 점진적 감소 ---
        battery_norm = max(0, 1.0 - self.step * 0.001)  # 500 step에서 50%

        return np.array([1.0, temp_norm, net_quality, request_size, battery_norm])

    def base_reward(self, action, ctx):
        """
        실제 데이터 기반 reward 모델:
        - Local: 발열 심하면 쓰로틀링으로 TPS 급감
        - Wi-Fi: 네트워크 나쁘면 지연/실패
        - BLE: 안정적이지만 큰 요청에는 느림
        """
        temp = ctx[1]
        net = ctx[2]
        req_size = ctx[3]

        if action == 0:  # Local
            # 실제 데이터: temp 높아지면 TPS 180->100 (거의 절반)
            if temp > 0.8:  # CRITICAL
                base = 0.3  # 심각한 쓰로틀링
            elif temp > 0.6:  # SEVERE
                base = 0.5
            elif temp > 0.4:  # MODERATE
                base = 0.7
            else:
                base = 0.9
            # 큰 요청은 Local이 유리
            if req_size > 0.5:
                base += 0.05
            return base

        elif action == 1:  # Wi-Fi (Cloud)
            # 네트워크 상태에 민감
            if net > 0.7:  # 네트워크 불량
                base = 0.2  # 타임아웃/실패 가능성
            elif net > 0.4:  # 혼잡
                base = 0.6
            else:
                base = 0.85
            # 큰 요청에 적합
            if req_size > 0.5:
                base += 0.1
            return min(1.0, base)

        elif action == 2:  # BLE
            # 안정적이지만 제한된 성능
            base = 0.65
            # 작은 요청에 효율적
            if req_size < 0.3:
                base += 0.1
            # 큰 요청은 느림
            elif req_size > 0.5:
                base -= 0.15
            return base

        raise ValueError("Invalid action")

    def update_state(self, action):
        """액션 후 상태 업데이트"""
        self.last_action = action
        if action != 1:
            self.consecutive_wifi = 0

# ================================================================
# 5) Link cost 함수 (기존과 동일)
# ================================================================
def apply_link_cost(prev_wifi_on, prev_tail_timer, wifi_on_now):
    link_penalty = 0.0
    tail_timer = prev_tail_timer
    wifi_on = prev_wifi_on

    if (not wifi_on) and wifi_on_now:
        link_penalty += SWITCH_ON_COST
        wifi_on = True
        tail_timer = 0
    elif wifi_on and (not wifi_on_now):
        wifi_on = False
        tail_timer = TAIL_STEPS

    if wifi_on:
        link_penalty += WIFI_HOLD_COST
    else:
        if tail_timer > 0:
            link_penalty += TAIL_COST
            tail_timer -= 1

    return link_penalty, wifi_on, tail_timer

# ================================================================
# 6) 알고리즘들 (5차원 context로 확장)
# ================================================================
N_FEATURES = 5  # [bias, temp, net, req_size, battery]
N_ARMS = 3

class LinUCB:
    def __init__(self, n_arms, n_features, alpha=1.0):
        self.n_arms = n_arms
        self.n_features = n_features
        self.alpha = alpha
        self.A = [np.identity(n_features) for _ in range(n_arms)]
        self.b = [np.zeros(n_features) for _ in range(n_arms)]

        self.last_action = -1
        self.wifi_on = False
        self.tail_timer = 0

    def select_arm(self, ctx):
        scores = []
        for a in range(self.n_arms):
            theta = np.linalg.solve(self.A[a], self.b[a])
            z = np.linalg.solve(self.A[a], ctx)
            mean = float(theta.T @ ctx)
            ucb = self.alpha * np.sqrt(float(ctx.T @ z))
            scores.append(mean + ucb)
        return int(np.argmax(scores))

    def update(self, action, ctx, reward):
        self.A[action] += np.outer(ctx, ctx)
        self.b[action] += reward * ctx
        self.last_action = action


class LinTS:
    def __init__(self, n_arms, n_features, rng, v=0.3):
        self.n_arms = n_arms
        self.n_features = n_features
        self.rng = rng
        self.v = v
        self.A = [np.identity(n_features) for _ in range(n_arms)]
        self.b = [np.zeros(n_features) for _ in range(n_arms)]

        self.last_action = -1
        self.wifi_on = False
        self.tail_timer = 0

    def select_arm(self, ctx):
        scores = []
        for a in range(self.n_arms):
            invA = np.linalg.inv(self.A[a])
            mu = invA @ self.b[a]
            cov = (self.v**2) * invA
            cov = (cov + cov.T) / 2 + 1e-6 * np.eye(cov.shape[0])
            sampled_theta = self.rng.multivariate_normal(mu, cov)
            scores.append(float(sampled_theta.T @ ctx))
        return int(np.argmax(scores))

    def update(self, action, ctx, reward):
        self.A[action] += np.outer(ctx, ctx)
        self.b[action] += reward * ctx
        self.last_action = action


class StaticRule:
    """
    기존 룰 기반 (하드코딩된 threshold)
    """
    def __init__(self):
        self.last_action = -1
        self.wifi_on = False
        self.tail_timer = 0

    def select_arm(self, ctx):
        temp = ctx[1]
        net = ctx[2]
        req_size = ctx[3]

        # 네트워크 아주 나쁨 -> Local
        if net > 0.7:
            return 0
        # 발열 심함 -> Wi-Fi (클라우드 오프로드)
        if temp > 0.6:
            return 1
        # 큰 요청 -> Wi-Fi
        if req_size > 0.5:
            return 1
        # 네트워크 혼잡 -> BLE
        if net > 0.4:
            return 2
        # 기본: Local
        return 0

    def update(self, action, ctx, reward):
        self.last_action = action


class AdaptiveRule:
    """
    개선된 룰 기반 (threshold 동적 조정)
    - 최근 성능을 보고 threshold 조정
    """
    def __init__(self):
        self.last_action = -1
        self.wifi_on = False
        self.tail_timer = 0

        # 이동 평균으로 threshold 조정
        self.temp_threshold = 0.6
        self.net_threshold = 0.5
        self.recent_rewards = []

    def select_arm(self, ctx):
        temp = ctx[1]
        net = ctx[2]
        req_size = ctx[3]

        if net > 0.7:
            return 0
        if temp > self.temp_threshold:
            return 1
        if req_size > 0.5:
            return 1
        if net > self.net_threshold:
            return 2
        return 0

    def update(self, action, ctx, reward):
        self.last_action = action
        self.recent_rewards.append(reward)

        # 최근 20개 reward 기반으로 threshold 미세 조정
        if len(self.recent_rewards) > 20:
            self.recent_rewards.pop(0)
            avg = np.mean(self.recent_rewards)
            if avg < 0.5:  # 성능 나쁘면 threshold 낮춤
                self.temp_threshold = max(0.4, self.temp_threshold - 0.01)
            elif avg > 0.7:  # 성능 좋으면 threshold 높임
                self.temp_threshold = min(0.8, self.temp_threshold + 0.01)

# ================================================================
# 7) Oracle (myopic)
# ================================================================
def myopic_oracle(env, ctx, common_noise, prev_action, prev_wifi_on, prev_tail_timer):
    best_action = None
    best_total = -1e9

    for a in [0, 1, 2]:
        raw = env.base_reward(a, ctx) + common_noise
        wifi_on_now = (a == 1)
        link_pen, _, _ = apply_link_cost(prev_wifi_on, prev_tail_timer, wifi_on_now)
        total = raw - link_pen

        if total > best_total:
            best_total = total
            best_action = a

    return best_action, best_total

# ================================================================
# 8) 시뮬레이션 실행 - 각 agent별 독립 환경
# ================================================================
print("\n=== 현실적 환경 시뮬레이션 시작 ===\n")

# 각 agent마다 독립적인 환경 (같은 seed로 시작하여 공정한 비교)
agent_configs = {
    "LinUCB": (LinUCB(n_arms=N_ARMS, n_features=N_FEATURES, alpha=1.0),
               RealisticEnvironment(np.random.default_rng(100))),
    "LinTS": (LinTS(n_arms=N_ARMS, n_features=N_FEATURES, rng=ts_rng, v=0.3),
              RealisticEnvironment(np.random.default_rng(100))),
    "StaticRule": (StaticRule(),
                   RealisticEnvironment(np.random.default_rng(100))),
    "AdaptiveRule": (AdaptiveRule(),
                     RealisticEnvironment(np.random.default_rng(100)))
}

results = {
    name: {
        "actions": [],
        "base_rewards": [],
        "total_rewards": [],
        "cum_total": [],
        "regret": [],
        "cum_regret": [],
        "wifi_on_ratio": [],
        "contexts": []
    } for name in agent_configs.keys()
}

# 공통 노이즈는 미리 생성 (공정한 비교)
common_noises = [noise_rng.normal(0, 0.03) for _ in range(STEPS)]

for name, (agent, env) in agent_configs.items():
    print(f"Running {name}...")

    for t in range(STEPS):
        ctx = env.get_context()
        common_noise = common_noises[t]

        prev_action = agent.last_action
        prev_wifi_on = agent.wifi_on
        prev_tail = agent.tail_timer

        # Emergency: thermal critical이면 Local 강제
        is_emergency = (ctx[1] > EMERGENCY_TEMP)

        # 선택
        if is_emergency:
            action = 0
        else:
            action = agent.select_arm(ctx)

        # Reward
        base_r = env.base_reward(action, ctx)
        raw_r = base_r + common_noise

        # Link cost
        wifi_on_now = (action == 1)
        link_pen, new_wifi_on, new_tail = apply_link_cost(prev_wifi_on, prev_tail, wifi_on_now)

        total_r = raw_r - link_pen

        # 업데이트
        agent.update(action, ctx, total_r)
        agent.wifi_on = new_wifi_on
        agent.tail_timer = new_tail

        # 환경 상태 업데이트 (agent의 선택이 환경에 영향)
        env.update_state(action)

        # Oracle regret
        _, oracle_total = myopic_oracle(env, ctx, common_noise, prev_action, prev_wifi_on, prev_tail)
        reg = max(0, oracle_total - total_r)  # 음수 regret 방지

        # 로그
        results[name]["actions"].append(action)
        results[name]["base_rewards"].append(base_r)
        results[name]["total_rewards"].append(total_r)
        results[name]["contexts"].append(ctx.copy())

        prev_cum = results[name]["cum_total"][-1] if results[name]["cum_total"] else 0.0
        results[name]["cum_total"].append(prev_cum + total_r)

        results[name]["regret"].append(reg)
        prev_creg = results[name]["cum_regret"][-1] if results[name]["cum_regret"] else 0.0
        results[name]["cum_regret"].append(prev_creg + reg)

        results[name]["wifi_on_ratio"].append(1.0 if new_wifi_on else 0.0)

# ================================================================
# 9) 결과 출력
# ================================================================
print("\n=== Final Results ===\n")
for name in agent_configs.keys():
    cum_total = results[name]["cum_total"][-1]
    cum_regret = results[name]["cum_regret"][-1]
    actions = np.array(results[name]["actions"])

    local_pct = np.sum(actions == 0) / len(actions) * 100
    wifi_pct = np.sum(actions == 1) / len(actions) * 100
    ble_pct = np.sum(actions == 2) / len(actions) * 100

    print(f"[{name}]")
    print(f"  Cumulative Total: {cum_total:.2f}")
    print(f"  Cumulative Regret: {cum_regret:.2f}")
    print(f"  Action Distribution: Local={local_pct:.1f}%, Wi-Fi={wifi_pct:.1f}%, BLE={ble_pct:.1f}%")
    print()

# ================================================================
# 10) 시각화
# ================================================================
fig, axes = plt.subplots(5, 1, figsize=(14, 16))

# Context 시각화용 (LinUCB 기준)
contexts = np.array(results["LinUCB"]["contexts"])

# 10-1) Context 변화
ax = axes[0]
ax.plot(contexts[:, 1], label='Temp (norm)', alpha=0.8)
ax.plot(contexts[:, 2], label='Net Quality (0=good)', alpha=0.8)
ax.plot(contexts[:, 3], label='Request Size', alpha=0.8)
ax.set_title("Context Over Time (Realistic Environment)")
ax.set_ylabel("Normalized Value")
ax.legend()
ax.grid(True, alpha=0.3)

# 10-2) Action History
ax = axes[1]
colors = {'LinUCB': 'C0', 'LinTS': 'C1', 'StaticRule': 'C2', 'AdaptiveRule': 'C3'}
for name in agent_configs.keys():
    ax.plot(results[name]["actions"], 'o', markersize=2, alpha=0.3, label=name, color=colors[name])
ax.set_yticks([0, 1, 2])
ax.set_yticklabels(["Local", "Wi-Fi", "BLE"])
ax.set_title("Action History")
ax.legend()
ax.grid(True, alpha=0.3)

# 10-3) Cumulative Total Reward
ax = axes[2]
for name in agent_configs.keys():
    ax.plot(results[name]["cum_total"], linewidth=2, label=name, color=colors[name])
ax.set_title("Cumulative Total Reward (higher is better)")
ax.set_ylabel("Cumulative Reward")
ax.legend()
ax.grid(True, alpha=0.3)

# 10-4) Cumulative Regret
ax = axes[3]
for name in agent_configs.keys():
    ax.plot(results[name]["cum_regret"], linewidth=2, label=name, color=colors[name])
ax.set_title("Cumulative Regret vs Myopic Oracle (lower is better)")
ax.set_ylabel("Cumulative Regret")
ax.legend()
ax.grid(True, alpha=0.3)

# 10-5) Moving Average Reward
ax = axes[4]
window = 30
for name in agent_configs.keys():
    rewards = np.array(results[name]["total_rewards"])
    if len(rewards) >= window:
        ma = np.convolve(rewards, np.ones(window)/window, mode='valid')
        ax.plot(range(window-1, len(rewards)), ma, linewidth=2, label=name, color=colors[name])
ax.set_title(f"Moving Average Reward (window={window})")
ax.set_xlabel("Time Steps")
ax.set_ylabel("Avg Reward")
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('C:\Project\JH\Xrbit\output\rl_realistic_results.png', dpi=150)
print("Plot saved to output\rl_realistic_results.png")

# ================================================================
# 11) 구간별 분석 (초반 vs 후반)
# ================================================================
print("\n=== 구간별 분석 ===")
segments = [
    (0, 100, "초반 (Cold Start)"),
    (100, 300, "중반 (Learning)"),
    (300, 500, "후반 (Converged)")
]

for name in agent_configs.keys():
    print(f"\n[{name}]")
    for s, e, label in segments:
        seg_rewards = np.array(results[name]["total_rewards"][s:e])
        seg_actions = np.array(results[name]["actions"][s:e])
        print(f"  {label}: avg_reward={np.mean(seg_rewards):.3f}, "
              f"L/W/B={np.sum(seg_actions==0)}/{np.sum(seg_actions==1)}/{np.sum(seg_actions==2)}")
