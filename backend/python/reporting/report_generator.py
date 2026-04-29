import os
import io
import json
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from enum import Enum
import uuid


class RiskLevel(Enum):
    HIGH = "高风险"
    MEDIUM_HIGH = "中高风险"
    MEDIUM = "中等风险"
    LOW = "低风险"


class ReportStatus(Enum):
    DRAFT = "草稿"
    PENDING_REVIEW = "待审核"
    APPROVED = "已审核"
    SIGNED = "已签名"
    ARCHIVED = "已归档"


@dataclass
class NoduleFinding:
    """结节发现记录"""
    nodule_id: int
    center: Dict[str, float]
    bbox: Dict[str, float]
    volume_mm3: float
    diameter_mm: float
    max_confidence: float
    mean_confidence: float
    risk_level: str
    clinical_impression: str = ""
    follow_up_recommendation: str = ""
    

@dataclass
class PatientInfo:
    """患者信息"""
    patient_id: str
    patient_name: str = ""
    age: Optional[int] = None
    gender: Optional[str] = None
    medical_record_number: str = ""
    insurance_number: str = ""
    contact_phone: str = ""


@dataclass
class StudyInfo:
    """检查信息"""
    study_id: str
    study_date: datetime
    study_type: str = "胸部CT"
    scanner_model: str = ""
    slice_thickness: float = 1.0
    kvp: float = 120.0
    ma: float = 200.0
    contrast_used: bool = False
    reconstruction_kernel: str = "Standard"


@dataclass
class DoctorInfo:
    """医生信息"""
    doctor_id: str
    doctor_name: str
    title: str = ""
    department: str = "放射科"
    license_number: str = ""
    signature: str = ""


@dataclass
class ReportTemplate:
    """报告模板"""
    template_id: str
    template_name: str
    template_type: str = "standard"
    sections: List[Dict[str, Any]] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.now)
    is_default: bool = False


@dataclass
class StructuredReport:
    """结构化报告"""
    report_id: str
    patient: PatientInfo
    study: StudyInfo
    findings: List[NoduleFinding]
    summary: str
    recommendations: List[str]
    impression: str = ""
    doctor: Optional[DoctorInfo] = None
    reviewer: Optional[DoctorInfo] = None
    status: ReportStatus = ReportStatus.DRAFT
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    signed_at: Optional[datetime] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class ReportGenerator:
    """
    结构化报告生成器
    符合医疗报告规范，支持多种输出格式
    """
    
    # 风险等级颜色
    RISK_COLORS = {
        "高风险": "#ef4444",
        "中高风险": "#f97316",
        "中等风险": "#eab308",
        "低风险": "#22c55e",
    }
    
    # 风险等级优先级
    RISK_PRIORITY = {
        "高风险": 0,
        "中高风险": 1,
        "中等风险": 2,
        "低风险": 3,
    }
    
    def __init__(self):
        self.default_template = self._create_default_template()
    
    def _create_default_template(self) -> ReportTemplate:
        """创建默认报告模板"""
        return ReportTemplate(
            template_id="default_001",
            template_name="标准肺结节检测报告",
            template_type="standard",
            sections=[
                {
                    "id": "patient_info",
                    "title": "患者信息",
                    "required": True,
                    "fields": ["patient_id", "patient_name", "age", "gender", "medical_record_number"]
                },
                {
                    "id": "study_info",
                    "title": "检查信息",
                    "required": True,
                    "fields": ["study_id", "study_date", "study_type", "scanner_model", "slice_thickness"]
                },
                {
                    "id": "findings",
                    "title": "影像表现",
                    "required": True,
                    "fields": ["nodule_count", "risk_distribution", "individual_findings"]
                },
                {
                    "id": "summary",
                    "title": "诊断摘要",
                    "required": True,
                    "fields": ["overall_assessment"]
                },
                {
                    "id": "recommendations",
                    "title": "医学建议",
                    "required": True,
                    "fields": ["follow_up", "additional_tests", "lifestyle"]
                },
                {
                    "id": "signature",
                    "title": "医师签名",
                    "required": True,
                    "fields": ["doctor_name", "title", "department", "signature_date", "license_number"]
                }
            ],
            is_default=True
        )
    
    def generate_report(
        self,
        patient_info: Dict[str, Any],
        study_info: Dict[str, Any],
        nodules: List[Dict[str, Any]],
        doctor_info: Optional[Dict[str, Any]] = None,
        additional_notes: str = "",
        template: Optional[ReportTemplate] = None
    ) -> StructuredReport:
        """
        生成结构化报告
        
        Args:
            patient_info: 患者信息字典
            study_info: 检查信息字典
            nodules: 结节列表
            doctor_info: 医生信息（可选）
            additional_notes: 附加备注
            template: 报告模板（可选，使用默认模板）
        
        Returns:
            StructuredReport: 结构化报告对象
        """
        # 转换为数据类
        patient = self._dict_to_patient_info(patient_info)
        study = self._dict_to_study_info(study_info)
        
        # 处理结节发现
        findings = [self._dict_to_nodule_finding(n) for n in nodules]
        
        # 按风险等级排序
        findings.sort(key=lambda f: self.RISK_PRIORITY.get(f.risk_level, 999))
        
        # 生成摘要
        summary = self._generate_summary(findings)
        
        # 生成建议
        recommendations = self._generate_recommendations(findings, additional_notes)
        
        # 生成印象
        impression = self._generate_impression(findings)
        
        # 医生信息
        doctor = None
        if doctor_info:
            doctor = self._dict_to_doctor_info(doctor_info)
        
        # 创建报告
        report = StructuredReport(
            report_id=str(uuid.uuid4()),
            patient=patient,
            study=study,
            findings=findings,
            summary=summary,
            recommendations=recommendations,
            impression=impression,
            doctor=doctor,
            metadata={
                "template_used": (template or self.default_template).template_name,
                "generated_by": "AI Report Generator v1.0",
                "ai_confidence_stats": self._calculate_confidence_stats(findings)
            }
        )
        
        return report
    
    def _dict_to_patient_info(self, data: Dict[str, Any]) -> PatientInfo:
        """字典转换为患者信息"""
        return PatientInfo(
            patient_id=str(data.get("patient_id", "")),
            patient_name=str(data.get("patient_name", "")),
            age=data.get("age"),
            gender=data.get("gender"),
            medical_record_number=str(data.get("medical_record_number", "")),
            insurance_number=str(data.get("insurance_number", "")),
            contact_phone=str(data.get("contact_phone", "")),
        )
    
    def _dict_to_study_info(self, data: Dict[str, Any]) -> StudyInfo:
        """字典转换为检查信息"""
        study_date = data.get("study_date")
        if isinstance(study_date, str):
            try:
                study_date = datetime.fromisoformat(study_date.replace("Z", "+00:00"))
            except:
                study_date = datetime.now()
        elif study_date is None:
            study_date = datetime.now()
        
        return StudyInfo(
            study_id=str(data.get("study_id", "")),
            study_date=study_date,
            study_type=str(data.get("study_type", "胸部CT")),
            scanner_model=str(data.get("scanner_model", "")),
            slice_thickness=float(data.get("slice_thickness", 1.0)),
            kvp=float(data.get("kvp", 120.0)),
            ma=float(data.get("ma", 200.0)),
            contrast_used=bool(data.get("contrast_used", False)),
            reconstruction_kernel=str(data.get("reconstruction_kernel", "Standard")),
        )
    
    def _dict_to_nodule_finding(self, data: Dict[str, Any]) -> NoduleFinding:
        """字典转换为结节发现"""
        risk_level = data.get("malignancy_risk", "低风险")
        
        # 生成临床印象
        clinical_impression = self._generate_clinical_impression(data)
        
        # 生成随访建议
        follow_up = self._generate_follow_up_recommendation(data)
        
        return NoduleFinding(
            nodule_id=int(data.get("id", 0)),
            center=data.get("center", {}),
            bbox=data.get("bbox", {}),
            volume_mm3=float(data.get("volume_mm3", 0)),
            diameter_mm=float(data.get("diameter_mm", 0)),
            max_confidence=float(data.get("max_confidence", 0)),
            mean_confidence=float(data.get("mean_confidence", 0)),
            risk_level=str(risk_level),
            clinical_impression=clinical_impression,
            follow_up_recommendation=follow_up,
        )
    
    def _dict_to_doctor_info(self, data: Dict[str, Any]) -> DoctorInfo:
        """字典转换为医生信息"""
        return DoctorInfo(
            doctor_id=str(data.get("doctor_id", "")),
            doctor_name=str(data.get("doctor_name", "")),
            title=str(data.get("title", "")),
            department=str(data.get("department", "放射科")),
            license_number=str(data.get("license_number", "")),
            signature=str(data.get("signature", "")),
        )
    
    def _generate_clinical_impression(self, nodule: Dict[str, Any]) -> str:
        """生成临床印象"""
        diameter = float(nodule.get("diameter_mm", 0))
        confidence = float(nodule.get("max_confidence", 0))
        risk = nodule.get("malignancy_risk", "低风险")
        
        if risk == "高风险":
            if diameter > 20:
                return f"该结节直径{diame:.1f}mm，体积较大，形态不规则，AI检测置信度{confidence:.1%}，高度怀疑恶性可能。"
            else:
                return f"该结节直径{diame:.1f}mm，AI检测置信度{confidence:.1%}，怀疑恶性可能，建议进一步检查。"
        
        elif risk in ["中高风险", "中等风险"]:
            if diameter > 10:
                return f"该结节直径{diame:.1f}mm，AI检测置信度{confidence:.1%}，存在恶性风险，需密切随访。"
            else:
                return f"该结节直径{diame:.1f}mm，AI检测置信度{confidence:.1%}，建议短期随访观察。"
        
        else:
            if diameter > 6:
                return f"该结节直径{diame:.1f}mm，AI检测置信度{confidence:.1%}，考虑良性可能性大，建议年度随访。"
            else:
                return f"该结节直径{diame:.1f}mm，为微小结节，AI检测置信度{confidence:.1%}，考虑良性可能大。"
    
    def _generate_follow_up_recommendation(self, nodule: Dict[str, Any]) -> str:
        """生成随访建议"""
        diameter = float(nodule.get("diameter_mm", 0))
        risk = nodule.get("malignancy_risk", "低风险")
        
        if risk == "高风险":
            return "建议尽快进行进一步检查，包括PET-CT或组织活检以明确诊断。"
        
        elif risk == "中高风险":
            if diameter > 15:
                return "建议3个月后CT随访，若结节增大或形态改变，建议进一步检查。"
            else:
                return "建议3个月后CT随访，观察结节大小及形态变化。"
        
        elif risk == "中等风险":
            if diameter > 8:
                return "建议6个月后CT随访，若无变化，可延长至年度随访。"
            else:
                return "建议6-12个月后CT随访观察。"
        
        else:
            if diameter > 5:
                return "建议12个月后CT复查确认稳定性。"
            else:
                return "建议年度体检随访。"
    
    def _generate_summary(self, findings: List[NoduleFinding]) -> str:
        """生成诊断摘要"""
        if not findings:
            return "本次胸部CT检查未发现明显肺结节征象。"
        
        # 统计各风险等级数量
        risk_counts = {}
        for f in findings:
            risk_counts[f.risk_level] = risk_counts.get(f.risk_level, 0) + 1
        
        # 构建摘要
        parts = []
        parts.append(f"本次检查共检测到{len(findings)}个肺结节。")
        
        if "高风险" in risk_counts:
            parts.append(f"其中{risk_counts['高风险']}个为高风险结节。")
        
        if "中高风险" in risk_counts or "中等风险" in risk_counts:
            medium_total = risk_counts.get("中高风险", 0) + risk_counts.get("中等风险", 0)
            if medium_total > 0:
                parts.append(f"{medium_total}个为中风险结节。")
        
        if "低风险" in risk_counts:
            parts.append(f"{risk_counts['低风险']}个为低风险结节。")
        
        # 最大结节信息
        max_nodule = max(findings, key=lambda f: f.diameter_mm)
        if max_nodule.diameter_mm > 0:
            parts.append(f"最大结节直径约{max_nodule.diameter_mm:.1f}mm。")
        
        return "".join(parts)
    
    def _generate_recommendations(
        self, 
        findings: List[NoduleFinding],
        additional_notes: str = ""
    ) -> List[str]:
        """生成医学建议"""
        recommendations = []
        
        if not findings:
            recommendations.append(
                "本次检查未发现明显异常肺结节。建议保持健康生活方式，定期进行健康体检。"
            )
        else:
            # 按风险等级分组处理
            high_risk = [f for f in findings if f.risk_level == "高风险"]
            medium_high_risk = [f for f in findings if f.risk_level == "中高风险"]
            medium_risk = [f for f in findings if f.risk_level == "中等风险"]
            low_risk = [f for f in findings if f.risk_level == "低风险"]
            
            if high_risk:
                recommendations.append(
                    f"对于{len(high_risk)}个高风险结节，建议尽快进行进一步检查，包括PET-CT或组织活检以明确诊断。"
                )
                recommendations.append(
                    "建议呼吸科或胸外科会诊，评估手术可能性及治疗方案。"
                )
            
            if medium_high_risk or medium_risk:
                medium_count = len(medium_high_risk) + len(medium_risk)
                recommendations.append(
                    f"对于{medium_count}个中风险结节，建议3个月后进行CT随访，观察结节大小、密度及形态变化。"
                )
                recommendations.append(
                    "如随访期间结节增大超过2mm或出现形态学改变，建议进一步检查。"
                )
            
            if low_risk:
                recommendations.append(
                    f"对于{len(low_risk)}个低风险结节，建议6-12个月后进行CT复查，确认结节稳定性。"
                )
                recommendations.append(
                    "低风险结节多为良性，但仍需定期监测。"
                )
        
        # 通用建议
        recommendations.append(
            "建议：戒烟（如适用），避免接触有害环境因素，保持健康生活方式，包括规律运动和均衡饮食。"
        )
        
        recommendations.append(
            "如有咳嗽、咯血、胸痛、呼吸困难等症状，请及时就医。"
        )
        
        # 添加医生备注
        if additional_notes:
            recommendations.append(f"医生备注：{additional_notes}")
        
        return recommendations
    
    def _generate_impression(self, findings: List[NoduleFinding]) -> str:
        """生成诊断印象"""
        if not findings:
            return "胸部CT平扫未见明显异常肺结节征象。"
        
        # 按风险等级统计
        risk_counts = {}
        for f in findings:
            risk_counts[f.risk_level] = risk_counts.get(f.risk_level, 0) + 1
        
        impressions = []
        
        if "高风险" in risk_counts:
            impressions.append(
                f"双肺可见{risk_counts['高风险']}个高度可疑结节，建议进一步检查明确性质。"
            )
        
        if "中高风险" in risk_counts:
            impressions.append(
                f"双肺可见{risk_counts['中高风险']}个中度可疑结节，建议短期随访。"
            )
        
        if "中等风险" in risk_counts:
            impressions.append(
                f"双肺可见{risk_counts['中等风险']}个可疑结节，建议定期随访。"
            )
        
        if "低风险" in risk_counts:
            impressions.append(
                f"双肺可见{risk_counts['低风险']}个低风险结节，多考虑为良性，建议年度随访。"
            )
        
        if not impressions:
            return "双肺可见小结节影，建议随访观察。"
        
        return "".join(impressions)
    
    def _calculate_confidence_stats(self, findings: List[NoduleFinding]) -> Dict[str, float]:
        """计算置信度统计"""
        if not findings:
            return {"avg_confidence": 0.0, "min_confidence": 0.0, "max_confidence": 0.0}
        
        confidences = [f.max_confidence for f in findings]
        
        return {
            "avg_confidence": sum(confidences) / len(confidences),
            "min_confidence": min(confidences),
            "max_confidence": max(confidences),
        }
    
    def export_to_dict(self, report: StructuredReport) -> Dict[str, Any]:
        """导出报告为字典格式"""
        return {
            "report_id": report.report_id,
            "patient": {
                "patient_id": report.patient.patient_id,
                "patient_name": report.patient.patient_name,
                "age": report.patient.age,
                "gender": report.patient.gender,
                "medical_record_number": report.patient.medical_record_number,
            },
            "study": {
                "study_id": report.study.study_id,
                "study_date": report.study.study_date.isoformat(),
                "study_type": report.study.study_type,
                "scanner_model": report.study.scanner_model,
            },
            "findings": [
                {
                    "nodule_id": f.nodule_id,
                    "center": f.center,
                    "bbox": f.bbox,
                    "volume_mm3": f.volume_mm3,
                    "diameter_mm": f.diameter_mm,
                    "max_confidence": f.max_confidence,
                    "mean_confidence": f.mean_confidence,
                    "risk_level": f.risk_level,
                    "clinical_impression": f.clinical_impression,
                    "follow_up_recommendation": f.follow_up_recommendation,
                }
                for f in report.findings
            ],
            "summary": report.summary,
            "recommendations": report.recommendations,
            "impression": report.impression,
            "doctor": {
                "doctor_id": report.doctor.doctor_id,
                "doctor_name": report.doctor.doctor_name,
                "title": report.doctor.title,
                "department": report.doctor.department,
            } if report.doctor else None,
            "status": report.status.value,
            "created_at": report.created_at.isoformat(),
            "updated_at": report.updated_at.isoformat(),
            "signed_at": report.signed_at.isoformat() if report.signed_at else None,
            "metadata": report.metadata,
            "statistics": {
                "total_nodules": len(report.findings),
                "high_risk_count": len([f for f in report.findings if f.risk_level == "高风险"]),
                "medium_high_risk_count": len([f for f in report.findings if f.risk_level == "中高风险"]),
                "medium_risk_count": len([f for f in report.findings if f.risk_level == "中等风险"]),
                "low_risk_count": len([f for f in report.findings if f.risk_level == "低风险"]),
            }
        }
    
    def export_to_json(self, report: StructuredReport, indent: int = 2) -> str:
        """导出报告为JSON格式"""
        data = self.export_to_dict(report)
        return json.dumps(data, ensure_ascii=False, indent=indent, default=str)
    
    def export_to_markdown(self, report: StructuredReport) -> str:
        """导出报告为Markdown格式"""
        lines = []
        
        # 标题
        lines.append("# 肺结节AI检测报告")
        lines.append("")
        lines.append(f"**报告编号**: {report.report_id}")
        lines.append(f"**生成时间**: {report.created_at.strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append(f"**状态**: {report.status.value}")
        lines.append("")
        lines.append("---")
        lines.append("")
        
        # 患者信息
        lines.append("## 患者信息")
        lines.append("")
        lines.append("| 字段 | 值 |")
        lines.append("|------|-----|")
        lines.append(f"| 患者ID | {report.patient.patient_id} |")
        lines.append(f"| 姓名 | {report.patient.patient_name or '-'} |")
        lines.append(f"| 年龄 | {report.patient.age or '-'}岁 |")
        lines.append(f"| 性别 | {report.patient.gender or '-'} |")
        lines.append(f"| 病历号 | {report.patient.medical_record_number or '-'} |")
        lines.append("")
        
        # 检查信息
        lines.append("## 检查信息")
        lines.append("")
        lines.append("| 字段 | 值 |")
        lines.append("|------|-----|")
        lines.append(f"| 检查ID | {report.study.study_id} |")
        lines.append(f"| 检查日期 | {report.study.study_date.strftime('%Y-%m-%d %H:%M:%S')} |")
        lines.append(f"| 检查类型 | {report.study.study_type} |")
        lines.append(f"| 设备型号 | {report.study.scanner_model or '-'} |")
        lines.append(f"| 层厚 | {report.study.slice_thickness}mm |")
        lines.append("")
        
        # 诊断摘要
        lines.append("## 诊断摘要")
        lines.append("")
        lines.append(f"> {report.summary}")
        lines.append("")
        
        # 统计信息
        stats = {
            "total_nodules": len(report.findings),
            "high_risk": len([f for f in report.findings if f.risk_level == "高风险"]),
            "medium_high_risk": len([f for f in report.findings if f.risk_level == "中高风险"]),
            "medium_risk": len([f for f in report.findings if f.risk_level == "中等风险"]),
            "low_risk": len([f for f in report.findings if f.risk_level == "低风险"]),
        }
        
        lines.append("### 检测统计")
        lines.append("")
        lines.append("| 指标 | 数量 |")
        lines.append("|------|------|")
        lines.append(f"| 总结节数 | {stats['total_nodules']} |")
        lines.append(f"| 高风险 | <span style='color:#ef4444'>{stats['high_risk']}</span> |")
        lines.append(f"| 中高风险 | <span style='color:#f97316'>{stats['medium_high_risk']}</span> |")
        lines.append(f"| 中等风险 | <span style='color:#eab308'>{stats['medium_risk']}</span> |")
        lines.append(f"| 低风险 | <span style='color:#22c55e'>{stats['low_risk']}</span> |")
        lines.append("")
        
        # 详细发现
        if report.findings:
            lines.append("## 详细发现")
            lines.append("")
            
            for finding in report.findings:
                risk_color = self.RISK_COLORS.get(finding.risk_level, "#666")
                lines.append(f"### 结节 #{finding.nodule_id}")
                lines.append("")
                lines.append(f"**风险等级**: <span style='color:{risk_color}'>**{finding.risk_level}**</span>")
                lines.append("")
                lines.append(f"- **位置**: ({finding.center.get('x', 0):.1f}, {finding.center.get('y', 0):.1f}, {finding.center.get('z', 0):.1f}) mm")
                lines.append(f"- **大小**: {finding.diameter_mm:.2f} mm (直径)")
                lines.append(f"- **体积**: {finding.volume_mm3:.1f} mm³")
                lines.append(f"- **AI置信度**: {finding.max_confidence:.1%}")
                lines.append("")
                lines.append(f"**临床印象**: {finding.clinical_impression}")
                lines.append("")
                lines.append(f"**随访建议**: {finding.follow_up_recommendation}")
                lines.append("")
                lines.append("---")
                lines.append("")
        
        # 诊断印象
        if report.impression:
            lines.append("## 诊断印象")
            lines.append("")
            lines.append(f"> {report.impression}")
            lines.append("")
        
        # 医学建议
        lines.append("## 医学建议")
        lines.append("")
        for i, rec in enumerate(report.recommendations, 1):
            lines.append(f"{i}. {rec}")
            lines.append("")
        
        # 医师签名
        lines.append("## 医师信息")
        lines.append("")
        if report.doctor:
            lines.append(f"**报告医师**: {report.doctor.doctor_name}")
            lines.append(f"**职称**: {report.doctor.title or '-'}")
            lines.append(f"**科室**: {report.doctor.department}")
            lines.append(f"**执业证号**: {report.doctor.license_number or '-'}")
        else:
            lines.append("*本报告由AI系统生成，需由医师审核确认*")
        
        if report.signed_at:
            lines.append(f"**签名时间**: {report.signed_at.strftime('%Y-%m-%d %H:%M:%S')}")
        
        lines.append("")
        lines.append("---")
        lines.append("")
        lines.append("*本报告仅供参考，最终诊断请以医师意见为准。*")
        lines.append("")
        lines.append(f"*生成系统: 肺结节AI检测系统 v1.0*")
        
        return "\n".join(lines)
    
    def export_to_html(self, report: StructuredReport) -> str:
        """导出报告为HTML格式"""
        # 这里可以实现完整的HTML导出
        # 包括样式、表格、颜色编码等
        html_template = """
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>肺结节AI检测报告</title>
    <style>
        body {{
            font-family: 'Microsoft YaHei', Arial, sans-serif;
            max-width: 900px;
            margin: 0 auto;
            padding: 40px;
            line-height: 1.8;
            color: #333;
        }}
        .report-header {{
            text-align: center;
            border-bottom: 2px solid #1976d2;
            padding-bottom: 20px;
            margin-bottom: 30px;
        }}
        .risk-high {{ color: #ef4444; font-weight: bold; }}
        .risk-medium-high {{ color: #f97316; font-weight: bold; }}
        .risk-medium {{ color: #eab308; font-weight: bold; }}
        .risk-low {{ color: #22c55e; font-weight: bold; }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
        }}
        th, td {{
            border: 1px solid #ddd;
            padding: 12px;
            text-align: left;
        }}
        th {{
            background-color: #f5f5f5;
            font-weight: bold;
        }}
        .section-title {{
            color: #1976d2;
            border-bottom: 1px solid #ddd;
            padding-bottom: 10px;
            margin-top: 30px;
            margin-bottom: 20px;
        }}
        .nodule-card {{
            border: 1px solid #ddd;
            border-radius: 8px;
            padding: 20px;
            margin: 15px 0;
        }}
        .summary-box {{
            background-color: #e3f2fd;
            border-left: 4px solid #1976d2;
            padding: 15px 20px;
            margin: 20px 0;
        }}
        .footer {{
            margin-top: 50px;
            padding-top: 20px;
            border-top: 1px solid #ddd;
            font-size: 12px;
            color: #666;
            text-align: center;
        }}
    </style>
</head>
<body>
    {content}
</body>
</html>
"""
        # 简化版本，实际使用时需要完整实现
        return html_template.replace("{content}", self.export_to_markdown(report))


# 单例实例
_report_generator = None


def get_report_generator() -> ReportGenerator:
    """获取报告生成器实例"""
    global _report_generator
    if _report_generator is None:
        _report_generator = ReportGenerator()
    return _report_generator
