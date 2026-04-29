import React, { useState, useEffect } from 'react';
import {
  Box,
  Paper,
  Typography,
  Chip,
  List,
  ListItem,
  ListItemButton,
  ListItemText,
  ListItemIcon,
  Divider,
  Accordion,
  AccordionSummary,
  AccordionDetails,
  LinearProgress,
  Button,
  IconButton,
  Tooltip,
  Dialog,
  DialogTitle,
  DialogContent,
  DialogActions,
} from '@mui/material';
import {
  RadioButtonUnchecked,
  ExpandMore,
  Warning,
  Info,
  CheckCircle,
  Description,
  Download,
  FileDownload,
  Calendar,
  LocalHospital,
  Person,
} from '@mui/icons-material';
import { Nodule, StructuredReport, RISK_COLORS, RiskLevel } from '../../types';

interface NoduleListProps {
  nodules: Nodule[];
  selectedNoduleId: number | null;
  onSelectNodule: (nodule: Nodule | null) => void;
}

const NoduleList: React.FC<NoduleListProps> = ({
  nodules,
  selectedNoduleId,
  onSelectNodule,
}) => {
  // 按风险等级分组
  const highRiskNodules = nodules.filter(n => n.malignancy_risk === '高风险');
  const mediumHighRiskNodules = nodules.filter(n => n.malignancy_risk === '中高风险');
  const mediumRiskNodules = nodules.filter(n => n.malignancy_risk === '中等风险');
  const lowRiskNodules = nodules.filter(n => n.malignancy_risk === '低风险');

  const riskGroups = [
    { label: '高风险', nodules: highRiskNodules, color: RISK_COLORS['高风险'], icon: <Warning /> },
    { label: '中高风险', nodules: mediumHighRiskNodules, color: RISK_COLORS['中高风险'], icon: <Warning /> },
    { label: '中等风险', nodules: mediumRiskNodules, color: RISK_COLORS['中等风险'], icon: <Info /> },
    { label: '低风险', nodules: lowRiskNodules, color: RISK_COLORS['低风险'], icon: <CheckCircle /> },
  ];

  if (nodules.length === 0) {
    return (
      <Paper sx={{ p: 3, textAlign: 'center' }}>
        <CheckCircle sx={{ fontSize: 48, color: 'success.main', mb: 2 }} />
        <Typography variant="h6" gutterBottom>
          未检测到结节
        </Typography>
        <Typography variant="body2" color="text.secondary">
          AI分析未发现明显异常结节
        </Typography>
      </Paper>
    );
  }

  return (
    <Box>
      <Box sx={{ mb: 2, display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
        <Typography variant="h6">
          检测结果
        </Typography>
        <Typography variant="body2" color="text.secondary">
          共检测到 {nodules.length} 个结节
        </Typography>
      </Box>

      {/* 风险概览 */}
      <Box sx={{ display: 'flex', gap: 1, mb: 2, flexWrap: 'wrap' }}>
        {riskGroups.map(group => (
          <Chip
            key={group.label}
            label={`${group.label}: ${group.nodules.length}`}
            size="small"
            sx={{
              backgroundColor: group.color + '20',
              color: group.color,
              border: `1px solid ${group.color}40`,
            }}
            icon={<RadioButtonUnchecked sx={{ fontSize: 12, color: group.color }} />}
          />
        ))}
      </Box>

      {/* 结节列表 */}
      <List disablePadding>
        {riskGroups.map(group => (
          group.nodules.length > 0 && (
            <Accordion
              key={group.label}
              defaultExpanded
              sx={{
                mb: 1,
                backgroundColor: group.color + '05',
                border: `1px solid ${group.color}20`,
                '&:before': { display: 'none' },
              }}
            >
              <AccordionSummary
                expandIcon={<ExpandMore />}
                sx={{
                  backgroundColor: group.color + '10',
                  borderBottom: `1px solid ${group.color}20`,
                }}
              >
                <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
                  <Warning sx={{ color: group.color, fontSize: 20 }} />
                  <Typography variant="subtitle1" sx={{ color: group.color }}>
                    {group.label}结节 ({group.nodules.length}个)
                  </Typography>
                </Box>
              </AccordionSummary>
              <AccordionDetails sx={{ p: 0 }}>
                <List disablePadding>
                  {group.nodules.map((nodule, index) => (
                    <React.Fragment key={nodule.id}>
                      <ListItemButton
                        selected={selectedNoduleId === nodule.id}
                        onClick={() => onSelectNodule(nodule)}
                        sx={{
                          borderLeft: selectedNoduleId === nodule.id 
                            ? `3px solid ${group.color}` 
                            : '3px solid transparent',
                          backgroundColor: selectedNoduleId === nodule.id 
                            ? group.color + '15' 
                            : 'transparent',
                          '&:hover': {
                            backgroundColor: group.color + '10',
                          },
                        }}
                      >
                        <ListItemIcon sx={{ minWidth: 36 }}>
                          <RadioButtonUnchecked 
                            sx={{ color: group.color, fontSize: 18 }} 
                          />
                        </ListItemIcon>
                        <ListItemText
                          primary={
                            <Typography variant="subtitle2">
                              结节 #{nodule.id}
                            </Typography>
                          }
                          secondary={
                            <Box>
                              <Typography variant="caption" color="text.secondary">
                                大小: {nodule.diameter_mm.toFixed(1)}mm | 
                                体积: {nodule.volume_mm3.toFixed(0)}mm³
                              </Typography>
                              <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, mt: 0.5 }}>
                                <LinearProgress
                                  variant="determinate"
                                  value={nodule.max_confidence * 100}
                                  sx={{
                                    width: 100,
                                    height: 4,
                                    borderRadius: 2,
                                    backgroundColor: group.color + '30',
                                    '& .MuiLinearProgress-bar': {
                                      backgroundColor: group.color,
                                    },
                                  }}
                                />
                                <Typography variant="caption" color="text.secondary">
                                  置信度: {(nodule.max_confidence * 100).toFixed(1)}%
                                </Typography>
                              </Box>
                            </Box>
                          }
                        />
                      </ListItemButton>
                      {index < group.nodules.length - 1 && (
                        <Divider variant="inset" component="li" />
                      )}
                    </React.Fragment>
                  ))}
                </List>
              </AccordionDetails>
            </Accordion>
          )
        ))}
      </List>
    </Box>
  );
};

interface NoduleDetailProps {
  nodule: Nodule | null;
}

const NoduleDetail: React.FC<NoduleDetailProps> = ({ nodule }) => {
  if (!nodule) {
    return (
      <Paper sx={{ p: 3, textAlign: 'center' }}>
        <RadioButtonUnchecked sx={{ fontSize: 48, color: 'text.disabled', mb: 2 }} />
        <Typography variant="h6" gutterBottom color="text.secondary">
          选择结节查看详情
        </Typography>
        <Typography variant="body2" color="text.secondary">
          点击左侧列表中的结节查看详细信息
        </Typography>
      </Paper>
    );
  }

  const riskColor = RISK_COLORS[nodule.malignancy_risk as RiskLevel];

  return (
    <Paper sx={{ p: 2 }}>
      <Box sx={{ display: 'flex', alignItems: 'center', gap: 2, mb: 2 }}>
        <RadioButtonUnchecked sx={{ fontSize: 32, color: riskColor }} />
        <Box>
          <Typography variant="h6">
            结节 #{nodule.id}
          </Typography>
          <Chip
            label={nodule.malignancy_risk}
            size="small"
            sx={{
              backgroundColor: riskColor + '20',
              color: riskColor,
              border: `1px solid ${riskColor}40`,
              fontWeight: 'bold',
            }}
          />
        </Box>
      </Box>

      <Divider sx={{ mb: 2 }} />

      <Box sx={{ display: 'grid', gridTemplateColumns: 'repeat(2, 1fr)', gap: 2 }}>
        <Box>
          <Typography variant="caption" color="text.secondary">
            位置 (mm)
          </Typography>
          <Typography variant="body2">
            X: {nodule.center.x.toFixed(1)}
          </Typography>
          <Typography variant="body2">
            Y: {nodule.center.y.toFixed(1)}
          </Typography>
          <Typography variant="body2">
            Z: {nodule.center.z.toFixed(1)}
          </Typography>
        </Box>

        <Box>
          <Typography variant="caption" color="text.secondary">
            大小
          </Typography>
          <Typography variant="body2">
            直径: {nodule.diameter_mm.toFixed(2)} mm
          </Typography>
          <Typography variant="body2">
            体积: {nodule.volume_mm3.toFixed(1)} mm³
          </Typography>
        </Box>

        <Box>
          <Typography variant="caption" color="text.secondary">
            置信度
          </Typography>
          <Box sx={{ mt: 1 }}>
            <LinearProgress
              variant="determinate"
              value={nodule.max_confidence * 100}
              sx={{
                height: 8,
                borderRadius: 4,
                backgroundColor: riskColor + '30',
                '& .MuiLinearProgress-bar': {
                  backgroundColor: riskColor,
                },
              }}
            />
            <Typography variant="body2" sx={{ mt: 0.5 }}>
              最高: {(nodule.max_confidence * 100).toFixed(1)}%
            </Typography>
            <Typography variant="caption" color="text.secondary">
              平均: {(nodule.mean_confidence * 100).toFixed(1)}%
            </Typography>
          </Box>
        </Box>

        <Box>
          <Typography variant="caption" color="text.secondary">
            边界框
          </Typography>
          <Typography variant="caption">
            X: [{nodule.bbox.x_min.toFixed(0)}, {nodule.bbox.x_max.toFixed(0)}]
          </Typography>
          <Typography variant="caption">
            Y: [{nodule.bbox.y_min.toFixed(0)}, {nodule.bbox.y_max.toFixed(0)}]
          </Typography>
          <Typography variant="caption">
            Z: [{nodule.bbox.z_min.toFixed(0)}, {nodule.bbox.z_max.toFixed(0)}]
          </Typography>
        </Box>
      </Box>

      <Divider sx={{ my: 2 }} />

      {/* 临床建议 */}
      <Box>
        <Typography variant="subtitle2" sx={{ mb: 1, display: 'flex', alignItems: 'center', gap: 0.5 }}>
          <LocalHospital fontSize="small" />
          临床建议
        </Typography>
        <Paper 
          variant="outlined" 
          sx={{ 
            p: 2, 
            backgroundColor: riskColor + '05',
            borderColor: riskColor + '30',
          }}
        >
          {nodule.malignancy_risk === '高风险' && (
            <Typography variant="body2">
              建议尽快进行进一步检查，包括PET-CT或组织活检以明确诊断。
              考虑呼吸科或胸外科会诊，评估手术可能性。
            </Typography>
          )}
          {nodule.malignancy_risk === '中高风险' && (
            <Typography variant="body2">
              建议3个月后进行CT随访，观察结节大小变化。
              若结节增大超过2mm，建议进一步检查。
            </Typography>
          )}
          {nodule.malignancy_risk === '中等风险' && (
            <Typography variant="body2">
              建议6个月后进行CT随访，观察结节稳定性。
              持续监测结节大小和密度变化。
            </Typography>
          )}
          {nodule.malignancy_risk === '低风险' && (
            <Typography variant="body2">
              建议12个月后进行CT复查确认结节稳定性。
              低风险结节通常为良性，但仍需定期监测。
            </Typography>
          )}
        </Paper>
      </Box>
    </Paper>
  );
};

interface ReportPreviewProps {
  report: StructuredReport | null;
  onDownload?: () => void;
}

const ReportPreview: React.FC<ReportPreviewProps> = ({ report, onDownload }) => {
  const [openDialog, setOpenDialog] = useState(false);

  if (!report) {
    return null;
  }

  return (
    <>
      <Paper sx={{ p: 2, mb: 2 }}>
        <Box sx={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', mb: 2 }}>
          <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
            <Description color="primary" />
            <Typography variant="h6">
              结构化诊断报告
            </Typography>
          </Box>
          <Box sx={{ display: 'flex', gap: 1 }}>
            <Tooltip title="下载PDF">
              <IconButton size="small" onClick={onDownload}>
                <FileDownload />
              </IconButton>
            </Tooltip>
            <Button
              size="small"
              variant="outlined"
              onClick={() => setOpenDialog(true)}
            >
              查看详情
            </Button>
          </Box>
        </Box>

        <Box sx={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: 2, mb: 2 }}>
          <Box sx={{ textAlign: 'center' }}>
            <Typography variant="h4" color="primary">
              {report.nodules_count}
            </Typography>
            <Typography variant="caption" color="text.secondary">
              总结节数
            </Typography>
          </Box>
          <Box sx={{ textAlign: 'center' }}>
            <Typography variant="h4" color="error">
              {report.high_risk_nodules}
            </Typography>
            <Typography variant="caption" color="text.secondary">
              高风险
            </Typography>
          </Box>
          <Box sx={{ textAlign: 'center' }}>
            <Typography variant="h4" color="warning.main">
              {report.medium_risk_nodules}
            </Typography>
            <Typography variant="caption" color="text.secondary">
              中风险
            </Typography>
          </Box>
          <Box sx={{ textAlign: 'center' }}>
            <Typography variant="h4" color="success.main">
              {report.low_risk_nodules}
            </Typography>
            <Typography variant="caption" color="text.secondary">
              低风险
            </Typography>
          </Box>
        </Box>

        <Box>
          <Typography variant="subtitle2" sx={{ mb: 1 }}>
            摘要
          </Typography>
          <Typography variant="body2" color="text.secondary">
            {report.summary}
          </Typography>
        </Box>

        {report.recommendations.length > 0 && (
          <Box sx={{ mt: 2 }}>
            <Typography variant="subtitle2" sx={{ mb: 1 }}>
              建议
            </Typography>
            <List dense disablePadding>
              {report.recommendations.slice(0, 2).map((rec, idx) => (
                <ListItem key={idx} disableGutters>
                  <ListItemText
                    primary={
                      <Typography variant="body2" color="text.secondary">
                        • {rec}
                      </Typography>
                    }
                  />
                </ListItem>
              ))}
            </List>
          </Box>
        )}

        <Box sx={{ mt: 2, display: 'flex', alignItems: 'center', gap: 1 }}>
          <Calendar fontSize="small" color="action" />
          <Typography variant="caption" color="text.secondary">
            生成时间: {new Date(report.generated_at).toLocaleString('zh-CN')}
          </Typography>
        </Box>
      </Paper>

      {/* 报告详情对话框 */}
      <Dialog
        open={openDialog}
        onClose={() => setOpenDialog(false)}
        maxWidth="md"
        fullWidth
      >
        <DialogTitle>
          <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
            <Description color="primary" />
            结构化诊断报告
          </Box>
        </DialogTitle>
        <DialogContent dividers>
          <Box sx={{ mb: 2 }}>
            <Typography variant="subtitle2" gutterBottom>
              患者信息
            </Typography>
            <Paper variant="outlined" sx={{ p: 2 }}>
              <Box sx={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 2 }}>
                <Box>
                  <Typography variant="caption" color="text.secondary">患者ID</Typography>
                  <Typography variant="body2">{report.patient_id}</Typography>
                </Box>
                <Box>
                  <Typography variant="caption" color="text.secondary">检查ID</Typography>
                  <Typography variant="body2">{report.study_id || '-'}</Typography>
                </Box>
                <Box>
                  <Typography variant="caption" color="text.secondary">报告ID</Typography>
                  <Typography variant="body2">{report.report_id}</Typography>
                </Box>
              </Box>
            </Paper>
          </Box>

          <Box sx={{ mb: 2 }}>
            <Typography variant="subtitle2" gutterBottom>
              诊断摘要
            </Typography>
            <Paper variant="outlined" sx={{ p: 2, backgroundColor: 'primary.50' }}>
              <Typography variant="body1">{report.summary}</Typography>
            </Paper>
          </Box>

          {report.findings.length > 0 && (
            <Box sx={{ mb: 2 }}>
              <Typography variant="subtitle2" gutterBottom>
                详细发现
              </Typography>
              <List>
                {report.findings.map((finding, idx) => (
                  <ListItem key={idx} divider>
                    <ListItemText
                      primary={
                        <Typography variant="subtitle2">
                          发现 #{finding['序号']}
                        </Typography>
                      }
                      secondary={
                        <Box sx={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 1, mt: 1 }}>
                          {Object.entries(finding).map(([key, value]) => (
                            key !== '序号' && (
                              <Box key={key}>
                                <Typography variant="caption" color="text.secondary">
                                  {key}
                                </Typography>
                                <Typography variant="body2">{value}</Typography>
                              </Box>
                            )
                          ))}
                        </Box>
                      }
                    />
                  </ListItem>
                ))}
              </List>
            </Box>
          )}

          {report.recommendations.length > 0 && (
            <Box>
              <Typography variant="subtitle2" gutterBottom>
                医学建议
              </Typography>
              <List>
                {report.recommendations.map((rec, idx) => (
                  <ListItem key={idx}>
                    <ListItemIcon>
                      <LocalHospital color="primary" />
                    </ListItemIcon>
                    <ListItemText primary={rec} />
                  </ListItem>
                ))}
              </List>
            </Box>
          )}
        </DialogContent>
        <DialogActions>
          <Button onClick={onDownload} startIcon={<Download />}>
            下载PDF
          </Button>
          <Button onClick={() => setOpenDialog(false)}>
            关闭
          </Button>
        </DialogActions>
      </Dialog>
    </>
  );
};

export { NoduleList, NoduleDetail, ReportPreview };
