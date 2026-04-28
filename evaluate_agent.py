from GroceryEnvCurriculum import GroceryEnvCurriculum
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
import numpy as np
import os
import csv
import json

# --- CONFIGURAÇÃO ---
MODEL_PATH = "rl_models/phase3_hard_final_v2"
NUM_EPISODES = 20

TARGET_ACTIONS = [
    "input#email",           # 0
    "input#telemovel",       # 1
    "input#cliente_id",      # 2
    "button#save-data-btn",  # 3
    "select#fruit-select",   # 4
    "input#fruit-weight",    # 5
    "button#add-fruit-btn",  # 6
    "select#vegetable-select",  # 7
    "input#vegetable-weight",   # 8
    "button#add-veg-btn",       # 9
    "select#common-select",     # 10
    "input#common-weight",      # 11
    "button#add-common-btn",    # 12
    "button#finalize-purchase-btn"  # 13
]

ACTION_NAMES = [
    "Email", "Telemóvel", "Cliente ID", "Guardar Cliente",
    "Selec Fruta", "Peso Fruta", "Add Fruta",
    "Selec Veg", "Peso Veg", "Add Veg",
    "Selec Comum", "Peso Comum", "Add Comum",
    "Finalizar"
]

if __name__ == '__main__':
    MODEL_FILEPATH = MODEL_PATH + ".zip"

    if not os.path.exists(MODEL_FILEPATH):
        print(f"❌ Modelo não encontrado: {MODEL_FILEPATH}")
        exit()

    print(f"📦 Carregando modelo: {MODEL_PATH}")

    vec_env = make_vec_env(
        lambda: GroceryEnvCurriculum(target_elements=TARGET_ACTIONS, difficulty='hard'),
        n_envs=1
    )

    model = PPO.load(MODEL_FILEPATH, env=vec_env, device="cpu")
    print("✅ Modelo carregado!\n")

    print(f"--- Avaliação ({NUM_EPISODES} Episódios) ---\n")

    os.makedirs("results", exist_ok=True)
    EVAL_CSV = "results/evaluation_results.csv"
    with open(EVAL_CSV, 'w', newline='') as f:
        csv.writer(f).writerow(['episode', 'steps', 'reward', 'success'])

    total_success = 0
    total_reward = 0
    action_frequency = np.zeros(len(TARGET_ACTIONS))
    episode_rewards = []
    episode_steps = []

    for episode in range(1, NUM_EPISODES + 1):
        obs = vec_env.reset()
        done = False
        episode_reward = 0
        step_count = 0
        episode_actions = []
        purchase_completed = False

        print(f"\n{'='*60}")
        print(f"EPISÓDIO {episode}/{NUM_EPISODES}")
        print(f"{'='*60}")

        while not done and step_count < 50:
            action, _states = model.predict(obs, deterministic=False)

            episode_actions.append(action[0])
            action_frequency[action[0]] += 1

            obs, reward, done, info = vec_env.step(action)

            episode_reward += reward[0]
            step_count += 1

            action_name = ACTION_NAMES[action[0]]
            reward_val = reward[0]

            if reward_val >= 200:
                purchase_completed = True
                print(f"  🏆 Step {step_count:2d}: {action_name:15s} → Reward: {reward_val:6.1f} [COMPRA COMPLETA]")
            elif reward_val > 10:
                print(f"  ✅ Step {step_count:2d}: {action_name:15s} → Reward: {reward_val:6.1f}")
            elif reward_val < -5:
                print(f"  ❌ Step {step_count:2d}: {action_name:15s} → Reward: {reward_val:6.1f}")
            else:
                print(f"  ⚪ Step {step_count:2d}: {action_name:15s} → Reward: {reward_val:6.1f}")

        total_reward += episode_reward
        episode_rewards.append(episode_reward)
        episode_steps.append(step_count)
        if purchase_completed:
            total_success += 1

        with open(EVAL_CSV, 'a', newline='') as f:
            csv.writer(f).writerow([episode, step_count, round(episode_reward, 2), 1 if purchase_completed else 0])

        print(f"\n📊 RESUMO:")
        print(f"  Steps: {step_count} | Reward: {episode_reward:.2f} | {'✅ COMPRA COMPLETA' if purchase_completed else '❌ SEM COMPRA'}")
        print(f"  Sequência: {[ACTION_NAMES[a] for a in episode_actions[:10]]}...")

    # RELATÓRIO FINAL
    print("\n" + "="*60)
    print("RELATÓRIO FINAL")
    print("="*60)

    avg_reward = total_reward / NUM_EPISODES
    success_rate = (total_success / NUM_EPISODES) * 100

    print(f"\n📈 MÉTRICAS:")
    print(f"  Taxa de Sucesso: {total_success}/{NUM_EPISODES} ({success_rate:.1f}%)")
    print(f"  Reward Médio:    {avg_reward:.2f}")

    print(f"\n📊 TOP AÇÕES:")
    action_freq_sorted = sorted(enumerate(action_frequency), key=lambda x: x[1], reverse=True)
    for idx, freq in action_freq_sorted[:5]:
        pct = (freq / action_frequency.sum()) * 100
        print(f"  {ACTION_NAMES[idx]:15s}: {int(freq):3d}x ({pct:4.1f}%)")

    print(f"\n🎯 ANÁLISE:")
    if success_rate >= 80:
        print(f"  ✅ Excelente! ({success_rate:.1f}%)")
    elif success_rate >= 50:
        print(f"  ⚠️  Aceitável ({success_rate:.1f}%)")
    else:
        print(f"  ❌ Taxa baixa ({success_rate:.1f}%) — considerar novo treino")

    print("="*60)

    # Guardar sumário em JSON
    success_steps = [s for s, r in zip(episode_steps, episode_rewards) if r > 400]
    summary = {
        "model": MODEL_PATH,
        "num_episodes": NUM_EPISODES,
        "success_count": int(total_success),
        "success_rate_pct": round(float(success_rate), 1),
        "avg_reward": round(float(avg_reward), 2),
        "avg_steps_success": round(float(np.mean(success_steps)), 1) if success_steps else None,
        "top_actions": {ACTION_NAMES[idx]: int(freq) for idx, freq in sorted(enumerate(action_frequency), key=lambda x: x[1], reverse=True)[:5]}
    }
    with open("results/evaluation_summary.json", 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\n💾 Resultados guardados em results/")

    # Gerar gráficos
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

        ax1.bar(range(1, NUM_EPISODES + 1), episode_rewards, color=['green' if r > 400 else 'steelblue' for r in episode_rewards])
        ax1.axhline(y=avg_reward, color='red', linestyle='--', label=f'Média: {avg_reward:.1f}')
        ax1.set_xlabel('Episódio')
        ax1.set_ylabel('Recompensa')
        ax1.set_title('Recompensa por Episódio de Avaliação')
        ax1.legend()

        cumulative_success = np.cumsum([1 if r > 400 else 0 for r in episode_rewards])
        cumulative_rate = cumulative_success / np.arange(1, NUM_EPISODES + 1) * 100
        ax2.plot(range(1, NUM_EPISODES + 1), cumulative_rate, color='green', linewidth=2)
        ax2.axhline(y=success_rate, color='red', linestyle='--', label=f'Final: {success_rate:.1f}%')
        ax2.set_xlabel('Episódio')
        ax2.set_ylabel('Taxa de Sucesso Cumulativa (%)')
        ax2.set_title('Taxa de Sucesso Cumulativa')
        ax2.set_ylim(0, 105)
        ax2.legend()

        plt.tight_layout()
        plt.savefig('results/evaluation_plots.png', dpi=150, bbox_inches='tight')
        print("📊 Gráfico guardado: results/evaluation_plots.png")
    except ImportError:
        print("⚠️  matplotlib não disponível — gráficos não gerados")

    vec_env.close()
