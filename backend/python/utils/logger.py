import logging
import os
import sys
from datetime import datetime
from typing import Optional


def setup_logger(
    name: str,
    log_file: Optional[str] = None,
    level: int = logging.INFO,
    format_str: Optional[str] = None
) -> logging.Logger:
    """
    配置日志记录器
    
    Args:
        name: 日志记录器名称
        log_file: 日志文件路径（可选）
        level: 日志级别
        format_str: 日志格式字符串
    
    Returns:
        配置好的日志记录器
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # 避免重复添加handler
    if logger.handlers:
        return logger
    
    # 默认格式
    if format_str is None:
        format_str = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    
    formatter = logging.Formatter(format_str, datefmt='%Y-%m-%d %H:%M:%S')
    
    # 控制台输出
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # 文件输出
    if log_file is not None:
        # 确保日志目录存在
        log_dir = os.path.dirname(log_file)
        if log_dir and not os.path.exists(log_dir):
            os.makedirs(log_dir, exist_ok=True)
        
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


class ComplianceLogger:
    """
    医疗合规日志记录器
    记录所有符合HIPAA等医疗法规要求的审计日志
    """
    
    def __init__(
        self,
        log_dir: str = './logs/compliance',
        retention_days: int = 365
    ):
        self.log_dir = log_dir
        self.retention_days = retention_days
        
        # 确保日志目录存在
        os.makedirs(log_dir, exist_ok=True)
        
        # 配置日志
        self.logger = setup_logger(
            name='compliance',
            log_file=os.path.join(log_dir, f'audit_{datetime.now().strftime("%Y%m%d")}.log'),
            level=logging.INFO,
            format_str='%(asctime)s|%(levelname)s|%(message)s'
        )
    
    def log_access(
        self,
        user_id: str,
        patient_id: str,
        action: str,
        resource: str,
        ip_address: str = None,
        success: bool = True
    ):
        """
        记录数据访问日志
        
        Args:
            user_id: 执行操作的用户ID
            patient_id: 患者ID
            action: 操作类型 (read, write, delete, export, etc.)
            resource: 访问的资源
            ip_address: IP地址
            success: 操作是否成功
        """
        log_entry = (
            f"TYPE=ACCESS|"
            f"USER={user_id}|"
            f"PATIENT={patient_id}|"
            f"ACTION={action}|"
            f"RESOURCE={resource}|"
            f"IP={ip_address or 'unknown'}|"
            f"SUCCESS={success}"
        )
        
        if success:
            self.logger.info(log_entry)
        else:
            self.logger.warning(log_entry)
    
    def log_data_modification(
        self,
        user_id: str,
        patient_id: str,
        action: str,
        data_type: str,
        old_hash: str = None,
        new_hash: str = None
    ):
        """
        记录数据修改日志
        
        Args:
            user_id: 执行操作的用户ID
            patient_id: 患者ID
            action: 操作类型 (create, update, delete)
            data_type: 数据类型
            old_hash: 修改前的数据哈希
            new_hash: 修改后的数据哈希
        """
        log_entry = (
            f"TYPE=MODIFICATION|"
            f"USER={user_id}|"
            f"PATIENT={patient_id}|"
            f"ACTION={action}|"
            f"DATA_TYPE={data_type}|"
            f"OLD_HASH={old_hash or 'N/A'}|"
            f"NEW_HASH={new_hash or 'N/A'}"
        )
        
        self.logger.info(log_entry)
    
    def log_security_event(
        self,
        event_type: str,
        user_id: str = None,
        details: str = None,
        severity: str = 'INFO'
    ):
        """
        记录安全事件
        
        Args:
            event_type: 事件类型
            user_id: 涉及的用户ID
            details: 详细信息
            severity: 严重程度 (INFO, WARNING, ERROR, CRITICAL)
        """
        log_entry = (
            f"TYPE=SECURITY|"
            f"EVENT={event_type}|"
            f"USER={user_id or 'unknown'}|"
            f"DETAILS={details or 'N/A'}"
        )
        
        if severity == 'CRITICAL':
            self.logger.critical(log_entry)
        elif severity == 'ERROR':
            self.logger.error(log_entry)
        elif severity == 'WARNING':
            self.logger.warning(log_entry)
        else:
            self.logger.info(log_entry)
    
    def log_model_inference(
        self,
        user_id: str,
        patient_id: str,
        study_id: str,
        inference_time_ms: float,
        nodules_detected: int,
        model_version: str
    ):
        """
        记录模型推理事件
        
        Args:
            user_id: 执行推理的用户ID
            patient_id: 患者ID
            study_id: 检查ID
            inference_time_ms: 推理时间（毫秒）
            nodules_detected: 检测到的结节数量
            model_version: 模型版本
        """
        log_entry = (
            f"TYPE=INFERENCE|"
            f"USER={user_id}|"
            f"PATIENT={patient_id}|"
            f"STUDY={study_id}|"
            f"INFERENCE_TIME={inference_time_ms:.2f}ms|"
            f"NODULES_DETECTED={nodules_detected}|"
            f"MODEL_VERSION={model_version}"
        )
        
        self.logger.info(log_entry)
    
    def log_report_generation(
        self,
        user_id: str,
        patient_id: str,
        study_id: str,
        report_id: str,
        report_type: str
    ):
        """
        记录报告生成事件
        
        Args:
            user_id: 生成报告的用户ID
            patient_id: 患者ID
            study_id: 检查ID
            report_id: 报告ID
            report_type: 报告类型
        """
        log_entry = (
            f"TYPE=REPORT|"
            f"USER={user_id}|"
            f"PATIENT={patient_id}|"
            f"STUDY={study_id}|"
            f"REPORT_ID={report_id}|"
            f"REPORT_TYPE={report_type}"
        )
        
        self.logger.info(log_entry)
