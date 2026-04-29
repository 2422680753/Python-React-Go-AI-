import os
import hashlib
import hmac
from typing import Optional, Tuple, Dict, Any
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.backends import default_backend
import base64
import json
from datetime import datetime, timedelta


class DataEncryptor:
    """
    患者数据加密器
    使用AES-256-GCM进行端到端加密
    符合医疗数据安全要求（HIPAA, GDPR等）
    """
    
    # 加密参数
    AES_KEY_SIZE = 32  # 256位
    NONCE_SIZE = 12    # GCM推荐使用12字节
    SALT_SIZE = 16
    PBKDF2_ITERATIONS = 600000  # 高迭代次数增强安全性
    
    def __init__(self, master_key: Optional[bytes] = None):
        """
        初始化加密器
        
        Args:
            master_key: 主密钥（如果为None则从环境变量或生成）
        """
        if master_key is None:
            # 尝试从环境变量获取
            env_key = os.environ.get('ENCRYPTION_MASTER_KEY')
            if env_key:
                master_key = base64.b64decode(env_key)
            else:
                # 生成临时密钥（仅用于开发环境）
                master_key = AESGCM.generate_key(bit_length=256)
                print("警告：使用临时生成的主密钥，请勿在生产环境使用！")
        
        self.master_key = master_key
        self.aesgcm = AESGCM(master_key)
    
    @staticmethod
    def generate_master_key() -> bytes:
        """生成新的主密钥"""
        return AESGCM.generate_key(bit_length=256)
    
    @staticmethod
    def derive_key_from_password(password: str, salt: Optional[bytes] = None) -> Tuple[bytes, bytes]:
        """
        从密码派生密钥
        使用PBKDF2进行密钥派生
        """
        if salt is None:
            salt = os.urandom(DataEncryptor.SALT_SIZE)
        
        kdf = PBKDF2HMAC(
            algorithm=hashes.SHA256(),
            length=DataEncryptor.AES_KEY_SIZE,
            salt=salt,
            iterations=DataEncryptor.PBKDF2_ITERATIONS,
            backend=default_backend()
        )
        
        key = kdf.derive(password.encode('utf-8'))
        return key, salt
    
    def encrypt(self, plaintext: bytes, associated_data: Optional[bytes] = None) -> bytes:
        """
        加密数据
        
        Args:
            plaintext: 明文数据
            associated_data: 附加认证数据（可选，用于完整性验证）
        
        Returns:
            加密后的数据（包含nonce和认证标签）
        """
        # 生成随机nonce
        nonce = os.urandom(self.NONCE_SIZE)
        
        # 加密
        ciphertext = self.aesgcm.encrypt(nonce, plaintext, associated_data)
        
        # 组合nonce和密文
        return nonce + ciphertext
    
    def decrypt(self, ciphertext_with_nonce: bytes, associated_data: Optional[bytes] = None) -> bytes:
        """
        解密数据
        
        Args:
            ciphertext_with_nonce: 包含nonce的密文
            associated_data: 附加认证数据
        
        Returns:
            解密后的明文
        """
        # 分离nonce和密文
        nonce = ciphertext_with_nonce[:self.NONCE_SIZE]
        ciphertext = ciphertext_with_nonce[self.NONCE_SIZE:]
        
        # 解密
        plaintext = self.aesgcm.decrypt(nonce, ciphertext, associated_data)
        
        return plaintext
    
    def encrypt_string(self, plaintext: str, associated_data: Optional[str] = None) -> str:
        """加密字符串"""
        ad_bytes = associated_data.encode('utf-8') if associated_data else None
        encrypted = self.encrypt(plaintext.encode('utf-8'), ad_bytes)
        return base64.b64encode(encrypted).decode('utf-8')
    
    def decrypt_string(self, ciphertext_b64: str, associated_data: Optional[str] = None) -> str:
        """解密字符串"""
        ad_bytes = associated_data.encode('utf-8') if associated_data else None
        ciphertext = base64.b64decode(ciphertext_b64)
        plaintext = self.decrypt(ciphertext, ad_bytes)
        return plaintext.decode('utf-8')
    
    def encrypt_dict(self, data: Dict[str, Any], associated_data: Optional[str] = None) -> str:
        """加密字典数据"""
        json_str = json.dumps(data, ensure_ascii=False, default=str)
        return self.encrypt_string(json_str, associated_data)
    
    def decrypt_dict(self, ciphertext_b64: str, associated_data: Optional[str] = None) -> Dict[str, Any]:
        """解密字典数据"""
        json_str = self.decrypt_string(ciphertext_b64, associated_data)
        return json.loads(json_str)


class PatientDataProtector:
    """
    患者数据保护器
    提供患者敏感数据的端到端加密保护
    符合医疗合规要求
    """
    
    # 敏感字段列表
    SENSITIVE_FIELDS = {
        'patient_name',
        'patient_id',
        'id_card',
        'phone',
        'email',
        'address',
        'birth_date',
        'medical_record_number',
        'insurance_number',
        'emergency_contact',
        'diagnosis',
        'treatment_plan',
        'medication',
        'allergies'
    }
    
    def __init__(self, encryptor: Optional[DataEncryptor] = None):
        self.encryptor = encryptor or DataEncryptor()
    
    def protect_patient_data(
        self,
        data: Dict[str, Any],
        patient_id: str
    ) -> Dict[str, Any]:
        """
        保护患者数据
        加密敏感字段，保留非敏感字段
        
        Args:
            data: 原始患者数据
            patient_id: 患者ID（用于生成关联数据）
        
        Returns:
            加密后的数据
        """
        protected = {}
        encrypted_fields = []
        
        for key, value in data.items():
            if key in self.SENSITIVE_FIELDS:
                # 加密敏感字段
                associated_data = f"{patient_id}:{key}".encode('utf-8')
                if isinstance(value, (dict, list)):
                    value_str = json.dumps(value, ensure_ascii=False, default=str)
                else:
                    value_str = str(value)
                
                encrypted = self.encryptor.encrypt_string(value_str, associated_data)
                protected[key] = encrypted
                encrypted_fields.append(key)
            else:
                # 非敏感字段直接保留
                protected[key] = value
        
        # 添加元数据
        protected['_encryption_meta'] = {
            'encrypted_fields': encrypted_fields,
            'encryption_time': datetime.now().isoformat(),
            'algorithm': 'AES-256-GCM'
        }
        
        return protected
    
    def unprotect_patient_data(
        self,
        protected_data: Dict[str, Any],
        patient_id: str
    ) -> Dict[str, Any]:
        """
        解密患者数据
        
        Args:
            protected_data: 加密后的患者数据
            patient_id: 患者ID
        
        Returns:
            解密后的原始数据
        """
        unprotected = {}
        encryption_meta = protected_data.get('_encryption_meta', {})
        encrypted_fields = set(encryption_meta.get('encrypted_fields', []))
        
        for key, value in protected_data.items():
            if key == '_encryption_meta':
                continue
            
            if key in encrypted_fields:
                # 解密敏感字段
                associated_data = f"{patient_id}:{key}".encode('utf-8')
                try:
                    decrypted = self.encryptor.decrypt_string(value, associated_data)
                    
                    # 尝试解析JSON
                    try:
                        unprotected[key] = json.loads(decrypted)
                    except json.JSONDecodeError:
                        unprotected[key] = decrypted
                except Exception as e:
                    # 解密失败，保留加密值并记录错误
                    unprotected[key] = value
                    unprotected[f'_{key}_decryption_error'] = str(e)
            else:
                # 非敏感字段直接保留
                unprotected[key] = value
        
        return unprotected


class DataHasher:
    """
    数据哈希工具
    用于数据完整性验证和密码存储
    """
    
    @staticmethod
    def hash_data(data: bytes, salt: Optional[bytes] = None) -> Tuple[str, bytes]:
        """
        使用SHA-256哈希数据
        
        Returns:
            (哈希值的十六进制字符串, 使用的salt)
        """
        if salt is None:
            salt = os.urandom(16)
        
        hasher = hashlib.sha256()
        hasher.update(salt)
        hasher.update(data)
        
        return hasher.hexdigest(), salt
    
    @staticmethod
    def hash_password(password: str) -> str:
        """
        安全哈希密码
        使用PBKDF2算法
        """
        salt = os.urandom(16)
        
        kdf = PBKDF2HMAC(
            algorithm=hashes.SHA256(),
            length=32,
            salt=salt,
            iterations=600000,
            backend=default_backend()
        )
        
        key = kdf.derive(password.encode('utf-8'))
        
        # 组合salt和key并编码
        combined = salt + key
        return base64.b64encode(combined).decode('utf-8')
    
    @staticmethod
    def verify_password(password: str, stored_hash: str) -> bool:
        """
        验证密码
        """
        try:
            combined = base64.b64decode(stored_hash)
            salt = combined[:16]
            stored_key = combined[16:]
            
            kdf = PBKDF2HMAC(
                algorithm=hashes.SHA256(),
                length=32,
                salt=salt,
                iterations=600000,
                backend=default_backend()
            )
            
            computed_key = kdf.derive(password.encode('utf-8'))
            
            return hmac.compare_digest(stored_key, computed_key)
        except Exception:
            return False
    
    @staticmethod
    def generate_checksum(data: bytes) -> str:
        """
        生成数据校验和
        用于验证数据完整性
        """
        hasher = hashlib.sha256()
        hasher.update(data)
        return hasher.hexdigest()
    
    @staticmethod
    def verify_checksum(data: bytes, expected_checksum: str) -> bool:
        """
        验证数据校验和
        """
        actual_checksum = DataHasher.generate_checksum(data)
        return hmac.compare_digest(actual_checksum, expected_checksum)


class SecureTokenGenerator:
    """
    安全令牌生成器
    用于生成一次性令牌、会话令牌等
    """
    
    @staticmethod
    def generate_token(length: int = 32) -> str:
        """
        生成安全随机令牌
        
        Args:
            length: 令牌字节长度
        
        Returns:
            Base64编码的令牌字符串
        """
        token_bytes = os.urandom(length)
        return base64.urlsafe_b64encode(token_bytes).decode('utf-8').rstrip('=')
    
    @staticmethod
    def generate_expiring_token(
        expires_in_minutes: int = 60,
        data: Optional[Dict] = None
    ) -> Tuple[str, datetime]:
        """
        生成带过期时间的令牌
        
        Returns:
            (令牌字符串, 过期时间)
        """
        expires_at = datetime.now() + timedelta(minutes=expires_in_minutes)
        
        token_data = {
            'expires_at': expires_at.isoformat(),
            'data': data or {}
        }
        
        # 生成随机令牌ID
        token_id = SecureTokenGenerator.generate_token(16)
        
        # 组合令牌数据（实际应用中应加密存储）
        token = f"{token_id}:{base64.urlsafe_b64encode(json.dumps(token_data).encode()).decode().rstrip('=')}"
        
        return token, expires_at
    
    @staticmethod
    def verify_expiring_token(token: str) -> Tuple[bool, Optional[Dict]]:
        """
        验证过期令牌
        
        Returns:
            (是否有效, 令牌数据)
        """
        try:
            parts = token.split(':')
            if len(parts) != 2:
                return False, None
            
            token_data_b64 = parts[1]
            # 添加可能缺失的padding
            token_data_b64 += '=' * (4 - len(token_data_b64) % 4) if len(token_data_b64) % 4 else ''
            
            token_data = json.loads(base64.urlsafe_b64decode(token_data_b64))
            
            expires_at = datetime.fromisoformat(token_data['expires_at'])
            
            if datetime.now() > expires_at:
                return False, token_data
            
            return True, token_data.get('data', {})
        except Exception:
            return False, None
