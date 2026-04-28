import gymnasium as gym
from gymnasium import spaces
import numpy as np
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.remote.webdriver import WebDriver as RemoteWebDriver
from selenium.webdriver.chrome.options import Options as ChromeOptions
import time
import os
import mysql.connector
from selenium.common.exceptions import UnexpectedAlertPresentException, NoAlertPresentException, NoSuchElementException, WebDriverException

# --- CONFIGURAÇÕES ---
APP_URL = os.environ.get("APP_URL", "http://mercearia-app:8000")
SELENIUM_HUB_URL = os.environ.get("SELENIUM_HUB_URL", "http://selenium-hub:4444/wd/hub")

DB_CONFIG = {
    "host": os.environ.get("DB_HOST", "database"),
    "user": os.environ.get("DB_USER", "root"),
    "password": os.environ.get("DB_PASS", "password"),
    "database": os.environ.get("DB_NAME", "mercearia_app_db"),
}

# --- REWARDS SIMPLES E CLAROS ---
REWARD_CORRECT_SEQUENCE = 20.0    # Seguiu ordem correta
REWARD_WRONG_SEQUENCE = -10.0     # Ação fora de ordem
REWARD_SUCCESS = 500.0             # Finalizou compra
REWARD_STEP_COST = -0.5            # Custo por passo

class GroceryEnvCurriculum(gym.Env):
    """
    Ambiente ULTRA-SIMPLIFICADO com curriculum learning.
    Estado = histórico das últimas 5 ações (não tenta detetar estado do browser)
    """
    metadata = {"render_modes": ["human"], "render_fps": 30}
    
    def __init__(self, target_elements, difficulty='easy'):
        super().__init__()
        
        self.target_elements = target_elements
        self.num_actions = len(target_elements)
        self.difficulty = difficulty  # 'easy', 'medium', 'hard'
        
        # ACTION SPACE
        self.action_space = spaces.Discrete(self.num_actions)

        # OBSERVATION SPACE: Últimas 5 ações + episode_length + email_filled + phone_filled + id_filled + client_saved + products_added + progress
        self.observation_space = spaces.Box(
            low=0,
            high=self.num_actions,
            shape=(12,),  # [last_action_1..5, episode_length, email_filled, phone_filled, id_filled, client_saved, products_added, progress]
            dtype=np.float32
        )

        self.driver: RemoteWebDriver = None
        self.db_conn = None
        self.action_history = []
        self.episode_length = 0
        self.progress = 0  # Conta só ações corretas (não avança em erros)
        self.client_saved = False
        self.products_added = 0
        self.email_filled = False
        self.phone_filled = False
        self.id_filled = False

    def _setup_db(self):
        """Conecta à base de dados MySQL"""
        try:
            self.db_conn = mysql.connector.connect(**DB_CONFIG)
            print("✅ Conexão BD estabelecida")
            return True
        except Exception as e:
            print(f"⚠️ BD não disponível (modo UI apenas): {e}")
            self.db_conn = None
            return False

    def _get_compras_count(self) -> int:
        """Retorna o número total de compras na BD"""
        if not self.db_conn:
            return -1
        try:
            self.db_conn.reconnect()
            cursor = self.db_conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM compras")
            return cursor.fetchone()[0]
        except Exception:
            return -1

    def _setup_driver(self):
        """Setup do Selenium"""
        chrome_options = ChromeOptions()
        print(f"Conectando ao Selenium Hub: {SELENIUM_HUB_URL}")

        try:
            self.driver = RemoteWebDriver(
                command_executor=SELENIUM_HUB_URL,
                options=chrome_options
            )
            self.driver.set_window_size(600, 800)
            return True
        except WebDriverException as e:
            print(f"❌ ERRO ao conectar Selenium Hub: {e}")
            return False
        
    def _handle_alert_if_present(self):
        """Fecha alertas e retorna texto"""
        try:
            alert = self.driver.switch_to.alert
            alert_text = alert.text
            alert.accept()
            return alert_text
        except NoAlertPresentException:
            return None
        except Exception:
            return None

    def _get_observation(self):
        """
        Estado = últimas 5 ações + episode_length + email_filled + phone_filled + id_filled + client_saved + products_added + progress
        """
        obs = np.zeros(12, dtype=np.float32)

        # Últimas 5 ações (0 se não houver)
        for i in range(5):
            if i < len(self.action_history):
                obs[i] = self.action_history[-(i+1)]

        # Comprimento do episódio (normalizado)
        obs[5] = min(self.episode_length / 50.0, 1.0)

        # Campos obrigatórios preenchidos
        obs[6] = 1.0 if self.email_filled else 0.0
        obs[7] = 1.0 if self.phone_filled else 0.0
        obs[8] = 1.0 if self.id_filled else 0.0

        # Estado do fluxo
        obs[9] = 1.0 if self.client_saved else 0.0
        obs[10] = min(self.products_added / 3.0, 1.0)

        # Progresso na sequência (normalizado por max sequência = 8)
        obs[11] = min(self.progress / 8.0, 1.0)

        return obs

    def step(self, action):
        """Executa ação com validação de sequência"""
        self.episode_length += 1

        reward, terminated, truncated = self._perform_action_curriculum(action)

        self.action_history.append(action)  # Append depois da validação (para observação)
        
        # Step limit
        if self.episode_length >= 50 and not terminated:
            truncated = True
            reward += -100.0  # Penalidade por não completar a tarefa em tempo
            
        observation = self._get_observation()
        info = {}
        
        return observation, reward, terminated, truncated, info

    def _perform_action_curriculum(self, action_index):
        """
        Valida sequência com base na DIFICULDADE
        """
        reward = REWARD_STEP_COST
        terminated = False
        truncated = False
        
        self._handle_alert_if_present()
        
        # ==================================
        # CURRICULUM LEARNING
        # ==================================
        
        if self.difficulty == 'easy':
            # FASE 1: Só precisa completar cliente (4 ações)
            expected_sequence = [0, 1, 2, 3]  # email, telemovel, id, save

            if self.progress < len(expected_sequence):
                if action_index == expected_sequence[self.progress]:
                    # Ação correta!
                    success = self._execute_selenium_action(action_index)
                    if success:
                        self.progress += 1
                        reward += REWARD_CORRECT_SEQUENCE
                        # Atualiza flags para consistência com fase hard
                        if action_index == 0: self.email_filled = True
                        elif action_index == 1: self.phone_filled = True
                        elif action_index == 2: self.id_filled = True
                        elif action_index == 3: self.client_saved = True
                        print(f"✅ Ação {action_index} correta! (+{REWARD_CORRECT_SEQUENCE})")

                        if self.progress == len(expected_sequence):
                            reward += REWARD_SUCCESS
                            terminated = True
                            print(f"🏆 SUCESSO FASE EASY! (+{REWARD_SUCCESS})")
                else:
                    reward += REWARD_WRONG_SEQUENCE
                    print(f"❌ Ação {action_index} fora de ordem! ({REWARD_WRONG_SEQUENCE})")

        elif self.difficulty == 'medium':
            # FASE 2: Cliente + 1 produto
            expected = [0, 1, 2, 3, 4, 5, 6]  # cliente + fruta

            if self.progress < len(expected):
                if action_index == expected[self.progress]:
                    success = self._execute_selenium_action(action_index)
                    if success:
                        self.progress += 1
                        reward += REWARD_CORRECT_SEQUENCE
                        # Atualiza flags para consistência com fase hard
                        if action_index == 0: self.email_filled = True
                        elif action_index == 1: self.phone_filled = True
                        elif action_index == 2: self.id_filled = True
                        elif action_index == 3: self.client_saved = True

                        if self.progress == len(expected):
                            reward += REWARD_SUCCESS
                            terminated = True
                            print(f"🏆 SUCESSO FASE MEDIUM! (+{REWARD_SUCCESS})")
                else:
                    reward += REWARD_WRONG_SEQUENCE
        
        elif self.difficulty == 'hard':
            # FASE 3: Sequência completa com validação UI + BD no final
            # email(0) → tel(1) → id(2) → save(3) → sel_fruta(4) → peso(5) → add_fruta(6) → finalizar(13)
            expected = [0, 1, 2, 3, 4, 5, 6, 13]

            if self.progress < len(expected):
                expected_action = expected[self.progress]

                if action_index == expected_action:
                    if expected_action == 13:  # Finalizar — verifica UI + BD
                        compras_antes = self._get_compras_count()
                        self._execute_selenium_action(action_index)
                        time.sleep(0.5)
                        alert_text = self._handle_alert_if_present()
                        compras_depois = self._get_compras_count()

                        ui_success = bool(alert_text and (
                            "completed" in alert_text.lower() or "sucesso" in alert_text.lower()
                        ))
                        db_success = compras_depois > compras_antes if compras_antes >= 0 else None

                        if ui_success and db_success:
                            self.progress += 1
                            reward += REWARD_CORRECT_SEQUENCE + REWARD_SUCCESS
                            terminated = True
                            print(f"🏆 SUCESSO REAL: UI + BD confirmados! (+{REWARD_SUCCESS})")
                        elif ui_success and db_success is False:
                            reward += REWARD_SUCCESS * 2
                            terminated = True
                            print(f"⚠️  BUG DETECTADO: UI=sucesso mas BD sem registo! (+{REWARD_SUCCESS * 2})")
                        elif ui_success and db_success is None:
                            self.progress += 1
                            reward += REWARD_CORRECT_SEQUENCE + REWARD_SUCCESS
                            terminated = True
                            print(f"🏆 SUCESSO (BD indisponível) (+{REWARD_SUCCESS})")
                        else:
                            reward += REWARD_WRONG_SEQUENCE * 2
                            print(f"❌ Finalização falhou! Alerta: {alert_text}")

                    elif expected_action == 3:  # Guardar cliente — verifica com alerta
                        self._execute_selenium_action(action_index)
                        time.sleep(0.5)
                        alert_text = self._handle_alert_if_present()
                        if alert_text and ("sucesso" in alert_text.lower() or "successfully" in alert_text.lower()):
                            self.progress += 1
                            self.client_saved = True
                            reward += REWARD_CORRECT_SEQUENCE
                            print(f"✅ Cliente guardado! ({self.progress}/{len(expected)})")
                        else:
                            reward += REWARD_WRONG_SEQUENCE
                            print(f"❌ Save falhou!")

                    else:  # Qualquer outro passo da sequência
                        success = self._execute_selenium_action(action_index)
                        self._handle_alert_if_present()
                        if success:
                            self.progress += 1
                            reward += REWARD_CORRECT_SEQUENCE
                            print(f"✅ Passo {self.progress}/{len(expected)} correto! (ação {action_index})")
                else:
                    reward += REWARD_WRONG_SEQUENCE
                    print(f"❌ Esperava ação {expected_action}, recebeu {action_index} ({REWARD_WRONG_SEQUENCE})")
        
        time.sleep(0.3)
        return reward, terminated, truncated
    
    def _execute_selenium_action(self, action_index):
        """Executa ação no Selenium (simplificado)"""
        selector = self.target_elements[action_index]
        
        try:
            element = self.driver.find_element(By.CSS_SELECTOR, selector)
            tag_name = element.tag_name
            
            if tag_name == "input":
                element.clear()
                if "email" in selector:
                    element.send_keys("test@test.com")
                elif "telemovel" in selector or "cliente_id" in selector:
                    element.send_keys("123456789")
                elif "weight" in selector:
                    element.send_keys("1.5")
                    
            elif tag_name == "select":
                from selenium.webdriver.support.ui import Select
                select = Select(element)
                if len(select.options) > 1:
                    select.select_by_index(1)
                    
            else:  # button
                element.click()
                
            return True
            
        except Exception as e:
            print(f"❌ Erro Selenium: {e}")
            return False

    def reset(self, seed=None, options=None):
        """Reset do ambiente"""
        super().reset(seed=seed)
        
        if not self.driver:
            if not self._setup_driver():
                raise Exception("Não foi possível inicializar WebDriver")

        if not self.db_conn:
            self._setup_db()
        
        self.action_history = []
        self.episode_length = 0
        self.progress = 0
        self.client_saved = False
        self.products_added = 0
        self.email_filled = False
        self.phone_filled = False
        self.id_filled = False
        self._handle_alert_if_present()
        self.driver.get(APP_URL)
        
        print(f"\n--- 🔄 Environment Reset [{self.difficulty.upper()}]: {APP_URL} ---")
        
        observation = self._get_observation()
        info = {}
        
        return observation, info

    def close(self):
        """Fecha WebDriver e BD"""
        if self.driver:
            self.driver.quit()
        if self.db_conn:
            self.db_conn.close()
