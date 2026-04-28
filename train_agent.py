from GroceryEnvCurriculum import GroceryEnvCurriculum
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback
import os
import csv

# --- CONFIGURAÇÃO ---
MODEL_SAVE_PATH = "rl_models"

# --- AÇÕES (mantém as mesmas) ---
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

LOG_FILE = "results/training_log.csv"


class EpisodeLoggerCallback(BaseCallback):
    def __init__(self, phase_name, verbose=0):
        super().__init__(verbose)
        self.phase_name = phase_name
        self.episode_num = 0

    def _on_training_start(self):
        os.makedirs("results", exist_ok=True)
        if not os.path.exists(LOG_FILE):
            with open(LOG_FILE, 'w', newline='') as f:
                csv.writer(f).writerow(['episode', 'phase', 'timestep', 'reward', 'length', 'success'])

    def _on_step(self):
        for info in self.locals.get('infos', []):
            if 'episode' in info:
                self.episode_num += 1
                r = info['episode']['r']
                l = info['episode']['l']
                with open(LOG_FILE, 'a', newline='') as f:
                    csv.writer(f).writerow([
                        self.episode_num,
                        self.phase_name,
                        self.num_timesteps,
                        round(r, 2),
                        l,
                        1 if r > 400 else 0
                    ])
        return True


if __name__ == '__main__':
    os.makedirs(MODEL_SAVE_PATH, exist_ok=True)
    
    print("="*60)
    print("🎓 CURRICULUM LEARNING - Treino em 3 Fases")
    print("="*60)
    
    # ========================================
    # FASE 1: EASY - Só cliente (4 ações)
    # ========================================
    print("\n📚 FASE 1: EASY - Aprender a preencher cliente")
    print("Objetivo: [email] → [telemovel] → [id] → [save]")
    print("-"*60)
    
    env_easy = make_vec_env(
        lambda: Monitor(GroceryEnvCurriculum(target_elements=TARGET_ACTIONS, difficulty='easy')),
        n_envs=1
    )

    model = PPO(
        "MlpPolicy",
        env_easy,
        verbose=1,
        learning_rate=0.0003,
        n_steps=512,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
    )

    print("Treinando Fase 1... (2000 steps)")
    model.learn(total_timesteps=2000, progress_bar=True, callback=EpisodeLoggerCallback("easy"))
    model.save(f"{MODEL_SAVE_PATH}/phase1_easy")
    print("✅ Fase 1 concluída!\n")
    
    env_easy.close()
    
    # ========================================
    # FASE 2: MEDIUM - Cliente + 1 produto
    # ========================================
    print("📚 FASE 2: MEDIUM - Adicionar produto ao carrinho")
    print("Objetivo: [cliente completo] → [selecionar fruta] → [peso] → [adicionar]")
    print("-"*60)
    
    env_medium = make_vec_env(
        lambda: Monitor(GroceryEnvCurriculum(target_elements=TARGET_ACTIONS, difficulty='medium')),
        n_envs=1
    )

    model.set_env(env_medium)

    print("Treinando Fase 2... (5000 steps)")
    model.learn(total_timesteps=5000, progress_bar=True, reset_num_timesteps=False, callback=EpisodeLoggerCallback("medium"))
    model.save(f"{MODEL_SAVE_PATH}/phase2_medium")
    print("✅ Fase 2 concluída!\n")
    
    env_medium.close()
    
    # ========================================
    # FASE 3: HARD - Fluxo completo
    # ========================================
    print("📚 FASE 3: HARD - Fluxo completo com finalização")
    print("Objetivo: Completar compra inteira e finalizar")
    print("-"*60)
    
    env_hard = make_vec_env(
        lambda: Monitor(GroceryEnvCurriculum(target_elements=TARGET_ACTIONS, difficulty='hard')),
        n_envs=1
    )

    model.set_env(env_hard)

    print("Treinando Fase 3... (25000 steps)")
    model.learn(total_timesteps=25000, progress_bar=True, reset_num_timesteps=False, callback=EpisodeLoggerCallback("hard"))
    model.save(f"{MODEL_SAVE_PATH}/phase3_hard_final")
    print("✅ Fase 3 concluída!\n")
    
    env_hard.close()
    
    # ========================================
    # FINAL
    # ========================================
    print("\n" + "="*60)
    print("🎉 TREINO COMPLETO!")
    print("="*60)
    print(f"Modelo final salvo em: {MODEL_SAVE_PATH}/phase3_hard_final.zip")
    print("\nPróximos passos:")
    print("1. Muda compose.yaml: command: ['python', 'evaluate_agent.py']")
    print("2. docker-compose up rl-agent")
