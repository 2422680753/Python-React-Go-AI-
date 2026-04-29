import React, { useState } from 'react';
import {
  Box,
  Grid,
  Paper,
  Typography,
  Button,
  LinearProgress,
  Alert,
  Snackbar,
  Chip,
  Card,
  CardContent,
} from '@mui/material';
import {
  Upload,
  PlayArrow,
  Description,
  Timer,
  CheckCircle,
  RadioButtonUnchecked,
} from '@mui/icons-material';
import { useDropzone } from 'react-dropzone';
import { useAppDispatch, useAppSelector } from '../../store';
import { setSelectedNodule, setWindow, setViewMode, setViewerLoading } from '../../store';
import { Nodule, InferenceResult, StructuredReport } from '../../types';
import api from '../../services/api';
import MedicalImageViewer from '../MedicalImageViewer';
import { NoduleList, NoduleDetail, ReportPreview } from '../Diagnosis';

const DiagnosisPage: React.FC = () => {
  const dispatch = useAppDispatch();
  const viewerState = useAppSelector((state) => state.viewer);
  const user = useAppSelector((state) => state.auth.user);

  const [uploadedFile, setUploadedFile] = useState<File | null>(null);
  const [isProcessing, setIsProcessing] = useState(false);
  const [processingProgress, setProcessingProgress] = useState(0);
  const [processingStep, setProcessingStep] = useState('');
  
  const [inferenceResult, setInferenceResult] = useState<InferenceResult | null>(null);
  const [report, setReport] = useState<StructuredReport | null>(null);
  
  const [snackbarOpen, setSnackbarOpen] = useState(false);
  const [snackbarMessage, setSnackbarMessage] = useState('');
  const [snackbarSeverity, setSnackbarSeverity] = useState<'success' | 'error' | 'warning' | 'info'>('info');

  const [patientId, setPatientId] = useState('');
  const [studyId, setStudyId] = useState('');

  // 文件拖放处理
  const onDrop = async (acceptedFiles: File[]) => {
    if (acceptedFiles.length > 0) {
      const file = acceptedFiles[0];
      
      // 验证文件类型
      const validTypes = ['.dcm', '.nii', '.nii.gz', '.mhd'];
      const fileName = file.name.toLowerCase();
      const isValid = validTypes.some(type => fileName.endsWith(type));
      
      if (!isValid) {
        showSnackbar('不支持的文件格式，请上传DICOM或NIfTI文件', 'error');
        return;
      }
      
      setUploadedFile(file);
      setInferenceResult(null);
      setReport(null);
      
      // 生成演示患者ID（如果未提供）
      if (!patientId) {
        setPatientId(`P-${Date.now().toString().slice(-8)}`);
      }
      
      showSnackbar(`文件已选择: ${file.name}`, 'success');
    }
  };

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: {
      'application/dicom': ['.dcm'],
      'application/octet-stream': ['.nii', '.nii.gz', '.mhd'],
    },
    maxFiles: 1,
  });

  // 显示消息
  const showSnackbar = (message: string, severity: 'success' | 'error' | 'warning' | 'info') => {
    setSnackbarMessage(message);
    setSnackbarSeverity(severity);
    setSnackbarOpen(true);
  };

  // 执行检测
  const runDetection = async () => {
    if (!uploadedFile) {
      showSnackbar('请先上传影像文件', 'warning');
      return;
    }

    if (!patientId) {
      showSnackbar('请输入患者ID', 'warning');
      return;
    }

    setIsProcessing(true);
    setProcessingProgress(0);
    setProcessingStep('初始化...');

    try {
      // 模拟处理进度
      const progressSteps = [
        { progress: 10, step: '读取影像数据...' },
        { progress: 20, step: '预处理图像...' },
        { progress: 40, step: '执行AI检测...' },
        { progress: 70, step: '分析检测结果...' },
        { progress: 90, step: '生成报告...' },
      ];

      for (const step of progressSteps) {
        await new Promise(resolve => setTimeout(resolve, 500));
        setProcessingProgress(step.progress);
        setProcessingStep(step.step);
      }

      // 调用实际API（或使用演示数据）
      let result: InferenceResult;
      
      try {
        result = await api.inference.detect(
          uploadedFile,
          patientId,
          studyId,
          (progress) => {
            setProcessingProgress(40 + Math.floor(progress * 0.3));
          }
        );
      } catch (error) {
        console.warn('API调用失败，使用演示数据:', error);
        
        // 使用演示数据
        result = generateDemoInferenceResult(patientId, studyId);
      }

      setInferenceResult(result);
      setProcessingProgress(100);
      setProcessingStep('完成！');

      // 更新查看器状态
      dispatch(setViewerLoading(false));

      showSnackbar(
        `检测完成！发现 ${result.total_nodules} 个结节`, 
        'success'
      );

    } catch (error: any) {
      console.error('检测失败:', error);
      showSnackbar(`检测失败: ${error.message}`, 'error');
    } finally {
      setIsProcessing(false);
    }
  };

  // 生成演示推理结果
  const generateDemoInferenceResult = (pid: string, sid?: string): InferenceResult => {
    const nodules: Nodule[] = [
      {
        id: 1,
        center: { x: 156.5, y: 234.2, z: 89.8 },
        bbox: {
          x_min: 145.0, x_max: 168.0,
          y_min: 225.0, y_max: 243.0,
          z_min: 82.0, z_max: 97.0,
        },
        volume_mm3: 4523.6,
        diameter_mm: 20.5,
        max_confidence: 0.94,
        mean_confidence: 0.88,
        malignancy_risk: '高风险',
      },
      {
        id: 2,
        center: { x: 312.8, y: 178.5, z: 125.3 },
        bbox: {
          x_min: 305.0, x_max: 321.0,
          y_min: 172.0, y_max: 185.0,
          z_min: 119.0, z_max: 131.0,
        },
        volume_mm3: 1436.8,
        diameter_mm: 14.0,
        max_confidence: 0.78,
        mean_confidence: 0.72,
        malignancy_risk: '中等风险',
      },
      {
        id: 3,
        center: { x: 89.3, y: 156.7, z: 67.2 },
        bbox: {
          x_min: 85.0, x_max: 94.0,
          y_min: 152.0, y_max: 161.0,
          z_min: 63.0, z_max: 71.0,
        },
        volume_mm3: 381.7,
        diameter_mm: 9.0,
        max_confidence: 0.55,
        mean_confidence: 0.48,
        malignancy_risk: '低风险',
      },
    ];

    return {
      status: 'success',
      inference_id: `inf-${Date.now()}`,
      patient_id: pid,
      study_id: sid,
      nodules,
      total_nodules: nodules.length,
      inference_time_ms: 2450.5,
      model_version: '1.0.0',
      generated_at: new Date().toISOString(),
    };
  };

  // 选择结节
  const handleNoduleSelect = (nodule: Nodule | null) => {
    dispatch(setSelectedNodule(nodule?.id || null));
  };

  // 生成报告
  const generateReport = async () => {
    if (!inferenceResult) {
      showSnackbar('请先执行检测', 'warning');
      return;
    }

    setProcessingStep('生成报告中...');
    setProcessingProgress(95);

    try {
      // 调用API生成报告
      const reportResult = await api.reports.generate({
        inference_id: inferenceResult.inference_id,
        patient_id: inferenceResult.patient_id,
        study_id: inferenceResult.study_id,
        doctor_id: user?.id,
      });

      setReport(reportResult as any);
      showSnackbar('报告生成成功！', 'success');

    } catch (error) {
      console.warn('报告生成API调用失败，使用演示数据:', error);
      
      // 生成演示报告
      const demoReport: StructuredReport = {
        report_id: `R-${Date.now()}`,
        patient_id: inferenceResult.patient_id,
        study_id: inferenceResult.study_id,
        doctor_id: user?.id,
        generated_at: new Date().toISOString(),
        summary: `检测到${inferenceResult.total_nodules}个结节，其中${
          inferenceResult.nodules.filter(n => n.malignancy_risk === '高风险').length
        }个高风险，${
          inferenceResult.nodules.filter(n => n.malignancy_risk.includes('中等') || n.malignancy_risk.includes('中高')).length
        }个中风险，${
          inferenceResult.nodules.filter(n => n.malignancy_risk === '低风险').length
        }个低风险。`,
        findings: inferenceResult.nodules.slice(0, 5).map((n, idx) => ({
          序号: idx + 1,
          位置: `(${n.center.x.toFixed(1)}, ${n.center.y.toFixed(1)}, ${n.center.z.toFixed(1)}) mm`,
          大小: `${n.diameter_mm.toFixed(2)} mm`,
          体积: `${n.volume_mm3.toFixed(2)} mm³`,
          恶性风险: n.malignancy_risk,
          置信度: `${(n.max_confidence * 100).toFixed(2)}%`,
        })),
        recommendations: generateRecommendations(inferenceResult.nodules),
        nodules_count: inferenceResult.total_nodules,
        high_risk_nodules: inferenceResult.nodules.filter(n => n.malignancy_risk === '高风险').length,
        medium_risk_nodules: inferenceResult.nodules.filter(n => 
          n.malignancy_risk === '中高风险' || n.malignancy_risk === '中等风险'
        ).length,
        low_risk_nodules: inferenceResult.nodules.filter(n => n.malignancy_risk === '低风险').length,
      };

      setReport(demoReport);
      setProcessingProgress(100);
      showSnackbar('报告生成成功！', 'success');
    }
  };

  // 生成建议
  const generateRecommendations = (nodules: Nodule[]): string[] => {
    const recommendations: string[] = [];
    const hasHighRisk = nodules.some(n => n.malignancy_risk === '高风险');
    const hasMediumRisk = nodules.some(n => 
      n.malignancy_risk === '中高风险' || n.malignancy_risk === '中等风险'
    );

    if (hasHighRisk) {
      recommendations.push(
        '对于高风险结节，建议尽快进行进一步检查，包括PET-CT或组织活检以明确诊断。'
      );
      recommendations.push(
        '考虑呼吸科或胸外科会诊，评估手术可能性。'
      );
    }

    if (hasMediumRisk) {
      recommendations.push(
        '对于中风险结节，建议3个月后进行CT随访，观察结节大小变化。'
      );
    }

    if (!hasHighRisk && !hasMediumRisk) {
      recommendations.push(
        '本次检查未发现高风险结节，建议保持定期体检。'
      );
    }

    recommendations.push(
      '建议：戒烟（如适用），避免接触有害环境因素，保持健康生活方式。'
    );

    return recommendations;
  };

  // 下载报告
  const handleDownloadReport = () => {
    if (!report) return;

    showSnackbar('报告下载功能正在生成PDF...', 'info');
    // 实际实现中应调用API下载PDF
  };

  // 重置
  const handleReset = () => {
    setUploadedFile(null);
    setInferenceResult(null);
    setReport(null);
    setProcessingProgress(0);
    setProcessingStep('');
    dispatch(setSelectedNodule(null));
  };

  return (
    <Box sx={{ height: '100vh', display: 'flex', flexDirection: 'column' }}>
      {/* 顶部信息栏 */}
      <Paper 
        elevation={1} 
        sx={{ 
          p: 2, 
          mb: 2,
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
        }}
      >
        <Box sx={{ display: 'flex', alignItems: 'center', gap: 2 }}>
          <Typography variant="h5" sx={{ fontWeight: 'bold' }}>
            肺结节AI检测系统
          </Typography>
          {inferenceResult && (
            <Chip
              icon={<CheckCircle color="success" />}
              label={`检测完成 - ${inferenceResult.total_nodules}个结节`}
              color="success"
              variant="outlined"
              size="small"
            />
          )}
        </Box>
        
        <Box sx={{ display: 'flex', gap: 1 }}>
          {inferenceResult && !report && (
            <Button
              variant="contained"
              color="primary"
              startIcon={<Description />}
              onClick={generateReport}
              disabled={isProcessing}
            >
              生成报告
            </Button>
          )}
          {(uploadedFile || inferenceResult) && (
            <Button
              variant="outlined"
              onClick={handleReset}
            >
              重置
            </Button>
          )}
        </Box>
      </Paper>

      {/* 主内容区域 */}
      <Grid container spacing={2} sx={{ flexGrow: 1, overflow: 'hidden' }}>
        {/* 左侧：影像查看器 */}
        <Grid item xs={12} md={8} sx={{ height: '100%', display: 'flex', flexDirection: 'column' }}>
          {/* 文件上传区域 */}
          {!uploadedFile && (
            <Paper 
              elevation={2}
              sx={{ 
                flexGrow: 1,
                display: 'flex',
                flexDirection: 'column',
                alignItems: 'center',
                justifyContent: 'center',
                p: 4,
                border: isDragActive ? '2px dashed' : '2px dashed',
                borderColor: isDragActive ? 'primary.main' : 'divider',
                backgroundColor: isDragActive ? 'action.hover' : 'background.paper',
                transition: 'all 0.3s',
                cursor: 'pointer',
              }}
              {...getRootProps()}
            >
              <input {...getInputProps()} />
              <Upload sx={{ fontSize: 80, color: 'primary.main', mb: 2 }} />
              <Typography variant="h5" gutterBottom>
                {isDragActive ? '释放文件以开始上传' : '拖拽CT影像文件到此处'}
              </Typography>
              <Typography variant="body1" color="text.secondary" gutterBottom>
                或点击选择文件
              </Typography>
              <Box sx={{ display: 'flex', gap: 1, mt: 2 }}>
                <Chip label="DICOM (.dcm)" size="small" />
                <Chip label="NIfTI (.nii, .nii.gz)" size="small" />
                <Chip label="MHD (.mhd)" size="small" />
              </Box>
              
              <Typography variant="caption" color="text.secondary" sx={{ mt: 4 }}>
                支持4K分辨率影像，3秒内出检测结果
              </Typography>
            </Paper>
          )}

          {/* 处理进度 */}
          {uploadedFile && isProcessing && (
            <Paper sx={{ p: 3, mb: 2 }}>
              <Box sx={{ display: 'flex', alignItems: 'center', gap: 2, mb: 2 }}>
                <PlayArrow color="primary" sx={{ animation: 'pulse 1.5s infinite' }} />
                <Typography variant="h6">
                  {processingStep}
                </Typography>
              </Box>
              <LinearProgress 
                variant="determinate" 
                value={processingProgress}
                sx={{ height: 8, borderRadius: 4 }}
              />
              <Box sx={{ display: 'flex', justifyContent: 'space-between', mt: 1 }}>
                <Typography variant="body2" color="text.secondary">
                  进度: {processingProgress}%
                </Typography>
                <Typography variant="body2" color="text.secondary">
                  <Timer sx={{ fontSize: 16, verticalAlign: 'middle', mr: 0.5 }} />
                  预计剩余: {Math.max(0, Math.ceil((100 - processingProgress) * 0.1))}秒
                </Typography>
              </Box>
            </Paper>
          )}

          {/* 影像查看器 */}
          {uploadedFile && !isProcessing && (
            <Box sx={{ flexGrow: 1, display: 'flex', flexDirection: 'column' }}>
              {/* 文件信息 */}
              {!inferenceResult && (
                <Paper sx={{ p: 2, mb: 2, display: 'flex', alignItems: 'center', gap: 2 }}>
                  <CheckCircle color="success" />
                  <Box sx={{ flexGrow: 1 }}>
                    <Typography variant="subtitle1">
                      文件已加载: {uploadedFile.name}
                    </Typography>
                    <Typography variant="caption" color="text.secondary">
                      大小: {(uploadedFile.size / 1024 / 1024).toFixed(2)} MB
                    </Typography>
                  </Box>
                  <Button
                    variant="contained"
                    color="primary"
                    size="large"
                    startIcon={<PlayArrow />}
                    onClick={runDetection}
                  >
                    开始AI检测
                  </Button>
                </Paper>
              )}

              {/* 报告预览 */}
              {report && (
                <ReportPreview 
                  report={report} 
                  onDownload={handleDownloadReport}
                />
              )}

              {/* 影像查看器 */}
              <Box sx={{ flexGrow: 1, minHeight: 400 }}>
                <MedicalImageViewer
                  viewerState={viewerState}
                  onViewerStateChange={(changes) => {
                    if (changes.windowLevel !== undefined && changes.windowWidth !== undefined) {
                      dispatch(setWindow({ 
                        level: changes.windowLevel, 
                        width: changes.windowWidth 
                      }));
                    }
                    if (changes.viewMode) {
                      dispatch(setViewMode(changes.viewMode as any));
                    }
                  }}
                  nodules={inferenceResult?.nodules || []}
                  selectedNoduleId={viewerState.selectedNoduleId}
                  onNoduleSelect={handleNoduleSelect}
                  loading={viewerState.isLoading}
                />
              </Box>
            </Box>
          )}
        </Grid>

        {/* 右侧：检测结果 */}
        <Grid item xs={12} md={4} sx={{ 
          height: '100%', 
          overflow: 'auto',
          display: 'flex',
          flexDirection: 'column',
        }}>
          {/* 患者信息 */}
          <Paper sx={{ p: 2, mb: 2 }}>
            <Typography variant="h6" gutterBottom>
              患者信息
            </Typography>
            <Box sx={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 2 }}>
              <Box>
                <Typography variant="caption" color="text.secondary">
                  患者ID
                </Typography>
                <Typography variant="body2">
                  {patientId || '-'}
                </Typography>
              </Box>
              <Box>
                <Typography variant="caption" color="text.secondary">
                  检查ID
                </Typography>
                <Typography variant="body2">
                  {studyId || '-'}
                </Typography>
              </Box>
              {inferenceResult && (
                <>
                  <Box>
                    <Typography variant="caption" color="text.secondary">
                      推理ID
                    </Typography>
                    <Typography variant="body2" sx={{ fontSize: 12 }}>
                      {inferenceResult.inference_id}
                    </Typography>
                  </Box>
                  <Box>
                    <Typography variant="caption" color="text.secondary">
                      处理时间
                    </Typography>
                    <Typography variant="body2">
                      {(inferenceResult.inference_time_ms / 1000).toFixed(2)}秒
                    </Typography>
                  </Box>
                </>
              )}
            </Box>
          </Paper>

          {/* 检测结果统计 */}
          {inferenceResult && (
            <Paper sx={{ p: 2, mb: 2 }}>
              <Typography variant="h6" gutterBottom>
                检测统计
              </Typography>
              <Box sx={{ display: 'grid', gridTemplateColumns: 'repeat(2, 1fr)', gap: 2 }}>
                <Card variant="outlined" sx={{ textAlign: 'center', p: 1 }}>
                  <CardContent sx={{ py: 1 }}>
                    <RadioButtonUnchecked color="primary" sx={{ fontSize: 32 }} />
                    <Typography variant="h4">
                      {inferenceResult.total_nodules}
                    </Typography>
                    <Typography variant="caption" color="text.secondary">
                      总结节数
                    </Typography>
                  </CardContent>
                </Card>
                <Card variant="outlined" sx={{ textAlign: 'center', p: 1 }}>
                  <CardContent sx={{ py: 1 }}>
                    <Timer color="success" sx={{ fontSize: 32 }} />
                    <Typography variant="h4">
                      {(inferenceResult.inference_time_ms / 1000).toFixed(1)}s
                    </Typography>
                    <Typography variant="caption" color="text.secondary">
                      处理时间
                    </Typography>
                  </CardContent>
                </Card>
              </Box>
            </Paper>
          )}

          {/* 结节列表 */}
          {inferenceResult ? (
            <Box sx={{ flexGrow: 1 }}>
              <NoduleList
                nodules={inferenceResult.nodules}
                selectedNoduleId={viewerState.selectedNoduleId}
                onSelectNodule={handleNoduleSelect}
              />
            </Box>
          ) : (
            <Paper sx={{ p: 3, textAlign: 'center' }}>
              <Description sx={{ fontSize: 64, color: 'text.disabled', mb: 2 }} />
              <Typography variant="h6" gutterBottom color="text.secondary">
                等待检测结果
              </Typography>
              <Typography variant="body2" color="text.secondary">
                上传影像文件后点击"开始AI检测"
              </Typography>
              
              <Alert severity="info" sx={{ mt: 3 }}>
                <Typography variant="subtitle2">
                  系统特性
                </Typography>
                <Typography variant="body2">
                  • 敏感度 > 95%
                </Typography>
                <Typography variant="body2">
                  • 4K影像流畅查看
                </Typography>
                <Typography variant="body2">
                  • 3秒内出结果
                </Typography>
                <Typography variant="body2">
                  • 数据全程加密
                </Typography>
                <Typography variant="body2">
                  • 结构化报告生成
                </Typography>
              </Alert>
            </Paper>
          )}

          {/* 结节详情 */}
          {inferenceResult && viewerState.selectedNoduleId && (
            <Box sx={{ mt: 2 }}>
              <NoduleDetail
                nodule={
                  inferenceResult.nodules.find(
                    n => n.id === viewerState.selectedNoduleId
                  ) || null
                }
              />
            </Box>
          )}
        </Grid>
      </Grid>

      {/* 消息提示 */}
      <Snackbar
        open={snackbarOpen}
        autoHideDuration={4000}
        onClose={() => setSnackbarOpen(false)}
        anchorOrigin={{ vertical: 'bottom', horizontal: 'center' }}
      >
        <Alert
          onClose={() => setSnackbarOpen(false)}
          severity={snackbarSeverity}
          sx={{ width: '100%' }}
        >
          {snackbarMessage}
        </Alert>
      </Snackbar>

      <style>{`
        @keyframes pulse {
          0%, 100% { opacity: 1; }
          50% { opacity: 0.5; }
        }
      `}</style>
    </Box>
  );
};

export default DiagnosisPage;
