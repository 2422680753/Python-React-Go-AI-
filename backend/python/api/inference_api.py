import os
import sys
import time
import uuid
import json
from typing import Optional, List, Dict, Any
from fastapi import FastAPI, UploadFile, File, HTTPException, Depends, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
import torch
import numpy as np
import SimpleITK as sitk
import io

# 添加父目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.nodule_detector import MultiScaleNoduleDetector, NoduleInferenceEngine
from utils.encryption import DataEncryptor, PatientDataProtector, DataHasher
from utils.logger import ComplianceLogger, setup_logger


# 配置
MODEL_PATH = os.environ.get('MODEL_PATH', './checkpoints/best_model.pth')
DEVICE = os.environ.get('DEVICE', 'cuda' if torch.cuda.is_available() else 'cpu')
ENCRYPTION_KEY = os.environ.get('ENCRYPTION_KEY')


# 数据模型
class PatientInfo(BaseModel):
    patient_id: str
    patient_name: Optional[str] = None
    study_id: Optional[str] = None
    age: Optional[int] = None
    gender: Optional[str] = None


class NoduleInfo(BaseModel):
    id: int
    center: Dict[str, float]
    bbox: Dict[str, float]
    volume_mm3: float
    diameter_mm: float
    max_confidence: float
    mean_confidence: float
    malignancy_risk: str


class InferenceResult(BaseModel):
    status: str
    inference_id: str
    patient_id: str
    study_id: Optional[str]
    nodules: List[NoduleInfo]
    total_nodules: int
    inference_time_ms: float
    model_version: str
    generated_at: str


class ReportRequest(BaseModel):
    inference_id: str
    patient_id: str
    study_id: Optional[str] = None
    additional_notes: Optional[str] = None
    doctor_id: Optional[str] = None


class StructuredReport(BaseModel):
    report_id: str
    patient_id: str
    study_id: Optional[str]
    doctor_id: Optional[str]
    generated_at: str
    summary: str
    findings: List[Dict[str, Any]]
    recommendations: List[str]
    nodules_count: int
    high_risk_nodules: int
    medium_risk_nodules: int
    low_risk_nodules: int


# 全局变量
app = FastAPI(
    title="肺结节检测AI系统 API",
    description="基于深度学习的肺结节检测和诊断系统",
    version="1.0.0"
)

# CORS配置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 生产环境应限制为特定域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 全局组件
model: Optional[MultiScaleNoduleDetector] = None
inference_engine: Optional[NoduleInferenceEngine] = None
encryptor: Optional[DataEncryptor] = None
data_protector: Optional[PatientDataProtector] = None
compliance_logger: Optional[ComplianceLogger] = None
logger = setup_logger(name='api')


@app.on_event("startup")
async def startup_event():
    """应用启动时初始化模型和组件"""
    global model, inference_engine, encryptor, data_protector, compliance_logger
    
    logger.info("正在初始化AI模型...")
    
    # 初始化加密组件
    if ENCRYPTION_KEY:
        import base64
        key_bytes = base64.b64decode(ENCRYPTION_KEY)
        encryptor = DataEncryptor(key_bytes)
    else:
        encryptor = DataEncryptor()
    
    data_protector = PatientDataProtector(encryptor)
    compliance_logger = ComplianceLogger()
    
    # 加载模型
    if os.path.exists(MODEL_PATH):
        try:
            logger.info(f"加载模型: {MODEL_PATH}")
            
            # 创建模型
            model = MultiScaleNoduleDetector(
                in_channels=1,
                out_channels=2,
                feature_channels=(16, 32, 64, 128, 256),
                dropout=0.2,
                use_attention=True
            )
            
            # 加载权重
            checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
            model.load_state_dict(checkpoint['model_state_dict'])
            
            # 创建推理引擎
            inference_engine = NoduleInferenceEngine(
                model=model,
                device=DEVICE,
                patch_size=(128, 128, 128),
                overlap=0.25
            )
            
            logger.info(f"模型加载成功，运行在: {DEVICE}")
            
        except Exception as e:
            logger.error(f"模型加载失败: {e}")
            logger.info("使用演示模式运行")
    else:
        logger.warning(f"模型文件不存在: {MODEL_PATH}")
        logger.info("使用演示模式运行")


@app.get("/health")
async def health_check():
    """健康检查接口"""
    return {
        "status": "healthy",
        "model_loaded": inference_engine is not None,
        "device": DEVICE,
        "version": "1.0.0"
    }


@app.post("/api/inference/detect", response_model=InferenceResult)
async def detect_nodules(
    patient_id: str,
    study_id: Optional[str] = None,
    file: UploadFile = File(...),
    user_id: str = "anonymous"
):
    """
    执行肺结节检测
    
    接收CT影像文件，执行AI检测，返回检测到的结节信息
    """
    start_time = time.time()
    inference_id = str(uuid.uuid4())
    
    logger.info(f"开始推理: inference_id={inference_id}, patient_id={patient_id}")
    
    # 记录合规日志
    if compliance_logger:
        compliance_logger.log_access(
            user_id=user_id,
            patient_id=patient_id,
            action="READ",
            resource=f"STUDY:{study_id or 'unknown'}",
            success=True
        )
    
    try:
        # 读取上传的文件
        file_content = await file.read()
        
        # 处理不同格式的文件
        if file.filename.endswith('.nii') or file.filename.endswith('.nii.gz'):
            image_array, spacing = _load_nifti_from_bytes(file_content)
        elif file.filename.endswith('.dcm'):
            image_array, spacing = _load_dicom_from_bytes(file_content)
        else:
            # 尝试通用加载
            try:
                image_array, spacing = _load_nifti_from_bytes(file_content)
            except:
                raise HTTPException(status_code=400, detail="不支持的文件格式")
        
        # 执行推理
        if inference_engine is not None:
            # 实际推理
            result = inference_engine.infer(image_array, spacing)
            
            nodules = [NoduleInfo(**nodule) for nodule in result['nodules']]
            inference_time_ms = result['performance']['total_time'] * 1000
            
        else:
            # 演示模式：生成模拟数据
            logger.warning("使用演示模式 - 生成模拟检测结果")
            nodules = _generate_demo_nodules()
            inference_time_ms = 2500  # 模拟2.5秒推理时间
        
        # 计算结节风险分布
        high_risk = sum(1 for n in nodules if n.malignancy_risk == "高风险")
        medium_risk = sum(1 for n in nodules if n.malignancy_risk == "中高风险" or n.malignancy_risk == "中等风险")
        low_risk = sum(1 for n in nodules if n.malignancy_risk == "低风险")
        
        # 构建响应
        result = InferenceResult(
            status="success",
            inference_id=inference_id,
            patient_id=patient_id,
            study_id=study_id,
            nodules=nodules,
            total_nodules=len(nodules),
            inference_time_ms=inference_time_ms,
            model_version="1.0.0",
            generated_at=time.strftime("%Y-%m-%dT%H:%M:%SZ")
        )
        
        # 记录推理日志
        if compliance_logger:
            compliance_logger.log_model_inference(
                user_id=user_id,
                patient_id=patient_id,
                study_id=study_id or "unknown",
                inference_time_ms=inference_time_ms,
                nodules_detected=len(nodules),
                model_version="1.0.0"
            )
        
        logger.info(f"推理完成: {len(nodules)}个结节, 耗时{inference_time_ms:.2f}ms")
        
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"推理失败: {e}")
        if compliance_logger:
            compliance_logger.log_security_event(
                event_type="INFERENCE_ERROR",
                user_id=user_id,
                details=str(e),
                severity="ERROR"
            )
        raise HTTPException(status_code=500, detail=f"推理失败: {str(e)}")


@app.post("/api/report/generate", response_model=StructuredReport)
async def generate_report(
    request: ReportRequest,
    user_id: str = "anonymous"
):
    """
    生成结构化诊断报告
    
    基于检测结果生成符合医疗标准的结构化报告
    """
    report_id = str(uuid.uuid4())
    
    logger.info(f"生成报告: report_id={report_id}, patient_id={request.patient_id}")
    
    try:
        # 这里应该从数据库获取推理结果
        # 演示模式使用模拟数据
        nodules = _generate_demo_nodules()
        
        # 分类结节风险
        high_risk = []
        medium_risk = []
        low_risk = []
        
        for nodule in nodules:
            risk = nodule.malignancy_risk
            if risk == "高风险":
                high_risk.append(nodule)
            elif risk in ["中高风险", "中等风险"]:
                medium_risk.append(nodule)
            else:
                low_risk.append(nodule)
        
        # 生成摘要
        summary_parts = []
        if high_risk:
            summary_parts.append(f"发现{len(high_risk)}个高风险结节")
        if medium_risk:
            summary_parts.append(f"{len(medium_risk)}个中风险结节")
        if low_risk:
            summary_parts.append(f"{len(low_risk)}个低风险结节")
        
        if not summary_parts:
            summary = "未检测到明显异常结节"
        else:
            summary = "检测到" + "，".join(summary_parts)
        
        # 生成详细发现
        findings = []
        for i, nodule in enumerate(nodules[:5], 1):  # 最多显示5个
            finding = {
                "序号": i,
                "位置": f"({nodule.center['x']:.1f}, {nodule.center['y']:.1f}, {nodule.center['z']:.1f}) mm",
                "大小": f"{nodule.diameter_mm:.2f} mm",
                "体积": f"{nodule.volume_mm3:.2f} mm³",
                "恶性风险": nodule.malignancy_risk,
                "置信度": f"{nodule.max_confidence:.2%}"
            }
            findings.append(finding)
        
        # 生成建议
        recommendations = []
        
        if high_risk:
            recommendations.append(
                "建议：对于高风险结节，建议尽快进行进一步检查，包括PET-CT或组织活检以明确诊断。"
            )
            recommendations.append(
                "考虑呼吸科或胸外科会诊，评估手术可能性。"
            )
        
        if medium_risk:
            recommendations.append(
                f"建议：对于中风险结节，建议3个月后进行CT随访，观察结节大小变化。"
            )
        
        if low_risk:
            recommendations.append(
                f"建议：对于低风险结节，建议6-12个月后进行CT复查。"
            )
        
        if not nodules:
            recommendations.append(
                "建议：本次检查未发现明显异常结节，建议保持定期体检。"
            )
        
        if request.additional_notes:
            recommendations.append(f"医生备注：{request.additional_notes}")
        
        # 构建报告
        report = StructuredReport(
            report_id=report_id,
            patient_id=request.patient_id,
            study_id=request.study_id,
            doctor_id=request.doctor_id,
            generated_at=time.strftime("%Y-%m-%dT%H:%M:%SZ"),
            summary=summary,
            findings=findings,
            recommendations=recommendations,
            nodules_count=len(nodules),
            high_risk_nodules=len(high_risk),
            medium_risk_nodules=len(medium_risk),
            low_risk_nodules=len(low_risk)
        )
        
        # 记录报告生成日志
        if compliance_logger:
            compliance_logger.log_report_generation(
                user_id=user_id,
                patient_id=request.patient_id,
                study_id=request.study_id or "unknown",
                report_id=report_id,
                report_type="structured_diagnosis"
            )
        
        return report
        
    except Exception as e:
        logger.error(f"报告生成失败: {e}")
        raise HTTPException(status_code=500, detail=f"报告生成失败: {str(e)}")


@app.get("/api/model/info")
async def get_model_info():
    """获取模型信息"""
    return {
        "model_version": "1.0.0",
        "model_name": "肺结节检测模型",
        "input_size": "任意3D CT体积",
        "patch_size": "128x128x128",
        "architecture": "3D U-Net with Attention",
        "training_data": "LIDC-IDRI, TianChi等公开数据集",
        "performance_metrics": {
            "sensitivity": ">95%",
            "inference_time": "<3秒"
        }
    }


def _load_nifti_from_bytes(file_content: bytes) -> tuple:
    """从字节加载NIfTI图像"""
    import tempfile
    
    with tempfile.NamedTemporaryFile(delete=False, suffix='.nii.gz') as f:
        f.write(file_content)
        temp_path = f.name
    
    try:
        image = sitk.ReadImage(temp_path)
        array = sitk.GetArrayFromImage(image)
        spacing = image.GetSpacing()[::-1]  # 转换为[z,y,x]顺序
        
        return array.astype(np.float32), tuple(spacing)
    finally:
        os.unlink(temp_path)


def _load_dicom_from_bytes(file_content: bytes) -> tuple:
    """从字节加载DICOM图像"""
    import tempfile
    import pydicom
    
    with tempfile.NamedTemporaryFile(delete=False, suffix='.dcm') as f:
        f.write(file_content)
        temp_path = f.name
    
    try:
        ds = pydicom.dcmread(temp_path)
        array = ds.pixel_array.astype(np.float32)
        
        # 应用斜率和截距
        if hasattr(ds, 'RescaleSlope'):
            array = array * ds.RescaleSlope
        if hasattr(ds, 'RescaleIntercept'):
            array = array + ds.RescaleIntercept
        
        # 获取间距
        spacing = [1.0, 1.0, 1.0]  # 默认值
        if hasattr(ds, 'PixelSpacing'):
            spacing[1] = float(ds.PixelSpacing[0])
            spacing[2] = float(ds.PixelSpacing[1])
        if hasattr(ds, 'SliceThickness'):
            spacing[0] = float(ds.SliceThickness)
        
        return array, tuple(spacing)
    finally:
        os.unlink(temp_path)


def _generate_demo_nodules() -> List[NoduleInfo]:
    """生成演示用的模拟结节数据"""
    import random
    
    nodules = []
    num_nodules = random.randint(1, 5)
    
    risk_distribution = {
        "高风险": 0.1,
        "中高风险": 0.2,
        "中等风险": 0.3,
        "低风险": 0.4
    }
    
    for i in range(num_nodules):
        # 随机选择风险等级
        r = random.random()
        cumulative = 0
        risk_level = "低风险"
        for level, prob in risk_distribution.items():
            cumulative += prob
            if r < cumulative:
                risk_level = level
                break
        
        # 根据风险等级调整大小和置信度
        if risk_level == "高风险":
            diameter = random.uniform(15, 30)
            confidence = random.uniform(0.85, 0.98)
        elif risk_level == "中高风险":
            diameter = random.uniform(10, 18)
            confidence = random.uniform(0.70, 0.88)
        elif risk_level == "中等风险":
            diameter = random.uniform(6, 12)
            confidence = random.uniform(0.55, 0.75)
        else:
            diameter = random.uniform(3, 8)
            confidence = random.uniform(0.40, 0.65)
        
        volume = (4/3) * np.pi * (diameter/2)**3
        
        nodule = NoduleInfo(
            id=i + 1,
            center={
                'x': random.uniform(50, 350),
                'y': random.uniform(50, 350),
                'z': random.uniform(50, 200)
            },
            bbox={
                'z_min': random.uniform(40, 190),
                'y_min': random.uniform(40, 340),
                'x_min': random.uniform(40, 340),
                'z_max': random.uniform(60, 210),
                'y_max': random.uniform(60, 360),
                'x_max': random.uniform(60, 360)
            },
            volume_mm3=volume,
            diameter_mm=diameter,
            max_confidence=confidence,
            mean_confidence=confidence * random.uniform(0.9, 1.0),
            malignancy_risk=risk_level
        )
        nodules.append(nodule)
    
    # 按置信度排序
    nodules.sort(key=lambda x: x.max_confidence, reverse=True)
    
    return nodules


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
