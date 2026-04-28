import gymnasium as gym
from gymnasium import spaces
import numpy as np
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.remote.webdriver import WebDriver as RemoteWebDriver 
from selenium.webdriver.chrome.options import Options as ChromeOptions
import time 
import os 
from selenium.common.exceptions import UnexpectedAlertPresentException, NoAlertPresentException, NoSuchElementException, WebDriverException

# --- CONFIGURAÇÕES ---
APP_URL = os.environ.get("APP_URL", "http://mercearia-app:8000")
SELENIUM_HUB_URL = os.environ.get("SELENIUM_HUB_URL", "http://selenium-hub:4444/wd/hub")

# --- REWARDS SIMPLES E CLAROS ---
REWARD_CORRECT_SEQUENCE = 20.0    # Seguiu ordem correta
REWARD_WRONG_SEQUENCE = -10.0     # Ação fora de ordem
REWARD_SUCCESS = 200.0             # Finalizou compra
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

        # OBSERVATION SPACE: Últimas 5 ações + número de ações no episódio
        # Muito mais simples que tentar detetar estado do browser!
        self.observation_space = spaces.Box(
            low=0,
            high=self.num_actions,
            shape=(6,),  # [last_action_1, last_action_2, ..., last_action_5, episode_length]
            dtype=np.float32
        )
        
        self.driver: RemoteWebDriver = None
        self.action_history = []
        self.episode_length = 0
        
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
        Estado = últimas 5 ações + comprimento do episódio
        MUITO mais confiável que tentar detetar estado do browser!
        """
        obs = np.zeros(6, dtype=np.float32)
        
        # Últimas 5 ações (0 se não houver)
        for i in range(5):
            if i < len(self.action_history):
                obs[i] = self.action_history[-(i+1)]
        
        # Comprimento do episódio (normalizado)
        obs[5] = min(self.episode_length / 50.0, 1.0)
        
        return obs

    def step(self, action):
        """Executa ação com validação de sequência"""
        self.episode_length += 1
        self.action_history.append(action)
        
        reward, terminated, truncated = self._perform_action_curriculum(action)
        
        # Step limit
        if self.episode_length >= 50 and not terminated:
            truncated = True
            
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
            
            if len(self.action_history) <= 4:
                if action_index == expected_sequence[len(self.action_history) - 1]:
                    # Ação correta!
                    success = self._execute_selenium_action(action_index)
                    if success:
                        reward += REWARD_CORRECT_SEQUENCE
                        print(f"✅ Ação {action_index} correta! (+{REWARD_CORRECT_SEQUENCE})")
                        
                        # Se completou as 4, sucesso!
                        if len(self.action_history) == 4:
                            reward += REWARD_SUCCESS
                            terminated = True
                            print(f"🏆 SUCESSO FASE EASY! (+{REWARD_SUCCESS})")
                else:
                    reward += REWARD_WRONG_SEQUENCE
                    print(f"❌ Ação {action_index} fora de ordem! ({REWARD_WRONG_SEQUENCE})")
        
        elif self.difficulty == 'medium':
            # FASE 2: Cliente + 1 produto
            expected = [0, 1, 2, 3, 4, 5, 6]  # cliente + fruta
            
            if len(self.action_history) <= 7:
                if action_index == expected[len(self.action_history) - 1]:
                    success = self._execute_selenium_action(action_index)
                    if success:
                        reward += REWARD_CORRECT_SEQUENCE
                        
                        if len(self.action_history) == 7:
                            reward += REWARD_SUCCESS
                            terminated = True
                            print(f"🏆 SUCESSO FASE MEDIUM! (+{REWARD_SUCCESS})")
                else:
                    reward += REWARD_WRONG_SEQUENCE
        
        elif self.difficulty == 'hard':
            # FASE 3: Fluxo completo (pode escolher ordem)
            # Valida só que não tenta finalizar sem ter feito cliente
            
            success = self._execute_selenium_action(action_index)
            
            # Verifica se finalizou
            alert_text = self._handle_alert_if_present()
            if alert_text:
                if "completed" in alert_text.lower() or "sucesso" in alert_text.lower():
                    reward += REWARD_SUCCESS
                    terminated = True
                    print(f"🏆 SUCESSO FASE HARD! (+{REWARD_SUCCESS})")
                elif "empty" in alert_text.lower() or "fill" in alert_text.lower():
                    reward += REWARD_WRONG_SEQUENCE * 2
                    print(f"❌ Tentou finalizar cedo! ({REWARD_WRONG_SEQUENCE * 2})")
            
            if success:
                reward += REWARD_CORRECT_SEQUENCE / 2  # Reward menor na fase hard
        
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
        
        self.action_history = []
        self.episode_length = 0
        self._handle_alert_if_present()
        self.driver.get(APP_URL)
        
        print(f"\n--- 🔄 Environment Reset [{self.difficulty.upper()}]: {APP_URL} ---")
        
        observation = self._get_observation()
        info = {}
        
        return observation, info

    def close(self):
        """Fecha WebDriver"""
        if self.driver:
            self.driver.quit()
