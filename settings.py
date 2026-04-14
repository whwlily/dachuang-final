import os
import json
from dotenv import load_dotenv
from urllib.parse import quote_plus

# 加载.env文件
load_dotenv()

class Settings:
    # 数据库
    DB_HOST = os.getenv('DB_HOST', '127.0.0.1')
    DB_PORT = int(os.getenv('DB_PORT', '3306'))
    DB_USER = os.getenv('DB_USER', 'root')
    DB_PASSWORD = quote_plus(os.getenv('DB_PASSWORD', ''))
    DB_NAME = os.getenv('DB_NAME', 'annotation_db')
    SQLALCHEMY_DATABASE_URI = (
        f"mysql+pymysql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
        "?charset=utf8mb4"
    )
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    
    # API
    DEEPSEEK_API_KEY = os.getenv('DEEPSEEK_API_KEY')
    DEEPSEEK_BASE_URL = os.getenv('DEEPSEEK_BASE_URL', 'https://api.deepseek.com')
    DEEPSEEK_MODEL = os.getenv('DEEPSEEK_MODEL', 'deepseek-chat')
    DEEPSEEK_TIMEOUT = int(os.getenv('DEEPSEEK_TIMEOUT', '90'))

    # 判决预测方法配置（四种方案）
    PREDICT_METHOD_DEFAULT = os.getenv('PREDICT_METHOD_DEFAULT', 'official_step')

    # 预测通道显示名称（可选自定义）
    # 用法：在 .env 中配置 PREDICT_METHOD_LABELS_JSON
    # 例如：{"official_step":"标准预测（DeepSeek）","self_hosted_lawgpt":"本地模型A","coze_workflow":"工作流B","langgraph_workflow":"多步骤工作流"}
    PREDICT_METHOD_LABELS_JSON = os.getenv('PREDICT_METHOD_LABELS_JSON', '').strip()

    @property
    def PREDICT_METHOD_LABELS(self):
        default_labels = {
            "official_step": "标准预测（推荐）",
            "self_hosted_lawgpt": "备用通道 A（预留）",
            "coze_workflow": "备用通道 B（预留）",
            "langgraph_workflow": "多步骤通道（预留）",
        }
        if not self.PREDICT_METHOD_LABELS_JSON:
            return default_labels
        try:
            parsed = json.loads(self.PREDICT_METHOD_LABELS_JSON)
            if not isinstance(parsed, dict):
                return default_labels
            merged = dict(default_labels)
            for key, value in parsed.items():
                if not key:
                    continue
                if isinstance(value, str) and value.strip():
                    merged[str(key)] = value.strip()
            return merged
        except Exception:
            return default_labels

    # 方案1：官方现成大模型（硅基流动）
    SILICONFLOW_API_KEY = os.getenv('SILICONFLOW_API_KEY')
    SILICONFLOW_BASE_URL = os.getenv('SILICONFLOW_BASE_URL', 'https://api.siliconflow.cn/v1')
    SILICONFLOW_MODEL = os.getenv('SILICONFLOW_MODEL', 'deepseek-ai/DeepSeek-V3.2')
    SILICONFLOW_TIMEOUT = int(os.getenv('SILICONFLOW_TIMEOUT', '90'))

    # 方案2：自部署微调模型（预留）
    SELF_HOSTED_MODEL_URL = os.getenv('SELF_HOSTED_MODEL_URL', '')
    SELF_HOSTED_API_KEY = os.getenv('SELF_HOSTED_API_KEY', '')
    SELF_HOSTED_MODEL_NAME = os.getenv('SELF_HOSTED_MODEL_NAME', 'lawgpt')
    SELF_HOSTED_TIMEOUT = int(os.getenv('SELF_HOSTED_TIMEOUT', '60'))

    # 方案3：Coze工作流（预留）
    COZE_WORKFLOW_URL = os.getenv('COZE_WORKFLOW_URL', '')
    COZE_API_KEY = os.getenv('COZE_API_KEY', '')
    COZE_PROJECT_ID = os.getenv('COZE_PROJECT_ID', '')
    COZE_SESSION_ID = os.getenv('COZE_SESSION_ID', '')
    COZE_TIMEOUT = int(os.getenv('COZE_TIMEOUT', '90'))
    
    # Flask
    SECRET_KEY = os.getenv('SECRET_KEY', 'dev-key')
    
    # 业务常量
    MAX_TITLE_LENGTH = 50
    MAX_SUMMARY_LENGTH = 500
    MAX_KEYWORDS = 10

settings = Settings()