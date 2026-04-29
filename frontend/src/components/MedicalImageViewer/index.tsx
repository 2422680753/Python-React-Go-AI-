import React, { useEffect, useRef, useState, useCallback } from 'react';
import { Box, Typography, Slider, IconButton, Tooltip, CircularProgress } from '@mui/material';
import {
  ZoomIn,
  ZoomOut,
  PanTool,
  RotateRight,
  Fullscreen,
  ChevronLeft,
  ChevronRight,
  Layers,
  RadioButtonUnchecked,
  Restore,
} from '@mui/icons-material';
import { ViewerState, CT_WINDOW_PRESETS, WindowPreset, Nodule } from '../types';

// Cornerstone 类型声明
declare global {
  interface Window {
    cornerstone: any;
    cornerstoneTools: any;
    cornerstoneWADOImageLoader: any;
    dicomParser: any;
  }
}

interface MedicalImageViewerProps {
  imageData?: ArrayBuffer;
  imageId?: string;
  viewerState: ViewerState;
  onViewerStateChange: (state: Partial<ViewerState>) => void;
  nodules?: Nodule[];
  onNoduleSelect?: (nodule: Nodule | null) => void;
  loading?: boolean;
  width?: number | string;
  height?: number | string;
}

type ToolMode = 'pan' | 'zoom' | 'window' | 'measure' | 'annotation';

const MedicalImageViewer: React.FC<MedicalImageViewerProps> = ({
  imageData,
  imageId,
  viewerState,
  onViewerStateChange,
  nodules = [],
  onNoduleSelect,
  loading = false,
  width = '100%',
  height = '100%',
}) => {
  const elementRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [currentTool, setCurrentTool] = useState<ToolMode>('pan');
  const [isDragging, setIsDragging] = useState(false);
  const [dragStart, setDragStart] = useState({ x: 0, y: 0 });
  const [imageLoaded, setImageLoaded] = useState(false);
  const [pixelData, setPixelData] = useState<Int16Array | null>(null);
  const [imageInfo, setImageInfo] = useState({
    rows: 512,
    cols: 512,
    minPixel: -1024,
    maxPixel: 1024,
  });

  // 模拟生成CT影像数据
  const generateDemoCTData = useCallback(() => {
    const rows = 512;
    const cols = 512;
    const data = new Int16Array(rows * cols);
    
    // 生成模拟CT数据
    for (let y = 0; y < rows; y++) {
      for (let x = 0; x < cols; x++) {
        const idx = y * cols + x;
        
        // 计算到中心的距离
        const centerX = cols / 2;
        const centerY = rows / 2;
        const dist = Math.sqrt((x - centerX) ** 2 + (y - centerY) ** 2);
        
        // 身体轮廓
        if (dist > 200) {
          data[idx] = -1024; // 空气
        } else if (dist > 180) {
          data[idx] = -50; // 脂肪
        } else if (dist > 160) {
          data[idx] = 30; // 肌肉
        } else {
          // 肺部区域
          if (dist < 100 && Math.random() > 0.95) {
            // 模拟血管
            data[idx] = 100;
          } else if (dist < 80) {
            data[idx] = -900 + Math.random() * 200; // 肺实质
          } else {
            data[idx] = -100 + Math.random() * 100;
          }
        }
      }
    }
    
    // 添加模拟结节
    nodules.forEach((nodule, index) => {
      // 将3D坐标转换为2D投影（简化）
      const noduleX = Math.floor(cols / 2 + (nodule.center.x - 200));
      const noduleY = Math.floor(rows / 2 + (nodule.center.y - 200));
      const radius = Math.floor(nodule.diameter_mm / 0.7); // 假设0.7mm/像素
      
      // 绘制结节
      for (let dy = -radius; dy <= radius; dy++) {
        for (let dx = -radius; dx <= radius; dx++) {
          const nx = noduleX + dx;
          const ny = noduleY + dy;
          
          if (nx >= 0 && nx < cols && ny >= 0 && ny < rows) {
            const distFromCenter = Math.sqrt(dx * dx + dy * dy);
            if (distFromCenter <= radius) {
              // 结节密度随距离中心递减
              const intensity = Math.floor(
                -600 + (1 - distFromCenter / radius) * 200 * nodule.max_confidence
              );
              data[ny * cols + nx] = intensity;
            }
          }
        }
      }
    });
    
    return { data, rows, cols };
  }, [nodules]);

  // 加载影像
  useEffect(() => {
    setImageLoaded(false);
    
    if (imageData) {
      // TODO: 处理真实DICOM数据
      console.log('加载DICOM数据:', imageData.byteLength);
      setImageLoaded(true);
    } else {
      // 生成演示数据
      const { data, rows, cols } = generateDemoCTData();
      setPixelData(data);
      setImageInfo({
        rows,
        cols,
        minPixel: -1024,
        maxPixel: 1024,
      });
      setImageLoaded(true);
    }
  }, [imageData, generateDemoCTData, viewerState.currentSlice]);

  // 渲染影像到canvas
  useEffect(() => {
    if (!canvasRef.current || !pixelData || !imageLoaded) return;

    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    // 设置canvas尺寸
    const { rows, cols, minPixel, maxPixel } = imageInfo;
    canvas.width = cols;
    canvas.height = rows;

    // 应用缩放
    const displayWidth = canvas.offsetWidth;
    const displayHeight = canvas.offsetHeight;
    const scaleX = displayWidth / cols;
    const scaleY = displayHeight / rows;
    const scale = Math.min(scaleX, scaleY) * viewerState.zoom;

    // 创建ImageData
    const imageDataObj = ctx.createImageData(cols, rows);
    const data = imageDataObj.data;

    // 应用窗宽窗位
    const { windowLevel, windowWidth } = viewerState;
    const windowMin = windowLevel - windowWidth / 2;
    const windowMax = windowLevel + windowWidth / 2;

    // 转换像素值到显示范围
    for (let i = 0; i < pixelData.length; i++) {
      const pixelValue = pixelData[i];
      
      // 应用窗宽窗位
      let displayValue = ((pixelValue - windowMin) / (windowMax - windowMin)) * 255;
      displayValue = Math.max(0, Math.min(255, displayValue));
      
      // 灰度值
      const idx = i * 4;
      data[idx] = displayValue;     // R
      data[idx + 1] = displayValue; // G
      data[idx + 2] = displayValue; // B
      data[idx + 3] = 255;          // A
    }

    // 清空画布
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    // 应用平移和缩放
    ctx.save();
    ctx.translate(
      displayWidth / 2 + viewerState.pan.x,
      displayHeight / 2 + viewerState.pan.y
    );
    ctx.scale(scale, scale);
    ctx.translate(-cols / 2, -rows / 2);

    // 绘制影像
    ctx.putImageData(imageDataObj, 0, 0);

    // 绘制结节标注
    nodules.forEach((nodule) => {
      const isSelected = nodule.id === viewerState.selectedNoduleId;
      
      // 转换结节坐标到图像空间
      const noduleX = cols / 2 + (nodule.center.x - 200);
      const noduleY = rows / 2 + (nodule.center.y - 200);
      const radius = nodule.diameter_mm / 0.7; // 0.7mm/像素

      // 绘制圆形
      ctx.beginPath();
      ctx.arc(noduleX, noduleY, radius, 0, 2 * Math.PI);
      
      // 根据风险等级设置颜色
      let color = '#22c55e'; // 绿色 - 低风险
      if (nodule.malignancy_risk === '高风险') {
        color = '#ef4444'; // 红色
      } else if (nodule.malignancy_risk === '中高风险') {
        color = '#f97316'; // 橙色
      } else if (nodule.malignancy_risk === '中等风险') {
        color = '#eab308'; // 黄色
      }

      ctx.strokeStyle = color;
      ctx.lineWidth = isSelected ? 3 : 2;
      ctx.stroke();

      // 如果选中，填充半透明
      if (isSelected) {
        ctx.fillStyle = color + '40'; // 25%透明度
        ctx.fill();
      }

      // 绘制标签
      ctx.fillStyle = color;
      ctx.font = 'bold 14px Arial';
      ctx.fillText(`#${nodule.id}`, noduleX + radius + 5, noduleY);
    });

    ctx.restore();

    // 绘制十字线中心点
    if (currentTool === 'window') {
      const centerX = displayWidth / 2 + viewerState.pan.x;
      const centerY = displayHeight / 2 + viewerState.pan.y;
      
      ctx.save();
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.5)';
      ctx.lineWidth = 1;
      
      ctx.beginPath();
      ctx.moveTo(centerX - 10, centerY);
      ctx.lineTo(centerX + 10, centerY);
      ctx.moveTo(centerX, centerY - 10);
      ctx.lineTo(centerX, centerY + 10);
      ctx.stroke();
      
      ctx.restore();
    }
  }, [
    pixelData,
    imageInfo,
    imageLoaded,
    viewerState,
    nodules,
    currentTool,
  ]);

  // 鼠标事件处理
  const handleMouseDown = useCallback((e: React.MouseEvent) => {
    if (!canvasRef.current) return;
    
    setIsDragging(true);
    setDragStart({ x: e.clientX, y: e.clientY });
  }, []);

  const handleMouseMove = useCallback((e: React.MouseEvent) => {
    if (!isDragging) return;

    const deltaX = e.clientX - dragStart.x;
    const deltaY = e.clientY - dragStart.y;

    switch (currentTool) {
      case 'pan':
        onViewerStateChange({
          pan: {
            x: viewerState.pan.x + deltaX,
            y: viewerState.pan.y + deltaY,
          },
        });
        break;

      case 'zoom':
        const zoomDelta = deltaY * 0.01;
        const newZoom = Math.max(0.1, Math.min(10, viewerState.zoom - zoomDelta));
        onViewerStateChange({ zoom: newZoom });
        break;

      case 'window':
        // 调整窗宽窗位
        const levelDelta = deltaY * 2;
        const widthDelta = deltaX * 2;
        
        onViewerStateChange({
          windowLevel: viewerState.windowLevel + levelDelta,
          windowWidth: Math.max(1, viewerState.windowWidth + widthDelta),
        });
        break;
    }

    setDragStart({ x: e.clientX, y: e.clientY });
  }, [isDragging, dragStart, currentTool, viewerState, onViewerStateChange]);

  const handleMouseUp = useCallback(() => {
    setIsDragging(false);
  }, []);

  const handleMouseLeave = useCallback(() => {
    setIsDragging(false);
  }, []);

  const handleWheel = useCallback((e: React.WheelEvent) => {
    e.preventDefault();
    
    const delta = e.deltaY * 0.001;
    const newZoom = Math.max(0.1, Math.min(10, viewerState.zoom - delta));
    
    onViewerStateChange({ zoom: newZoom });
  }, [viewerState.zoom, onViewerStateChange]);

  // 切换工具
  const tools: { mode: ToolMode; icon: React.ReactNode; tooltip: string }[] = [
    { mode: 'pan', icon: <PanTool />, tooltip: '平移' },
    { mode: 'zoom', icon: <ZoomIn />, tooltip: '缩放' },
    { mode: 'window', icon: <Layers />, tooltip: '窗宽窗位' },
  ];

  // 重置视图
  const handleReset = () => {
    onViewerStateChange({
      zoom: 1,
      pan: { x: 0, y: 0 },
      windowLevel: -600,
      windowWidth: 1500,
    });
  };

  // 应用窗宽窗位预设
  const applyWindowPreset = (preset: WindowPreset) => {
    onViewerStateChange({
      windowLevel: preset.level,
      windowWidth: preset.width,
    });
  };

  if (loading) {
    return (
      <Box
        sx={{
          width,
          height,
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          backgroundColor: '#1a1a2e',
        }}
      >
        <Box sx={{ textAlign: 'center' }}>
          <CircularProgress size={60} sx={{ mb: 2 }} />
          <Typography variant="body1" color="text.secondary">
            加载影像中...
          </Typography>
        </Box>
      </Box>
    );
  }

  return (
    <Box
      sx={{
        width,
        height,
        position: 'relative',
        backgroundColor: '#1a1a2e',
        overflow: 'hidden',
        borderRadius: 1,
      }}
    >
      {/* 影像显示区域 */}
      <Box
        sx={{
          position: 'absolute',
          top: 0,
          left: 0,
          right: 0,
          bottom: 80,
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          cursor: currentTool === 'pan' ? (isDragging ? 'grabbing' : 'grab') : 
                  currentTool === 'zoom' ? 'ns-resize' :
                  currentTool === 'window' ? 'crosshair' : 'default',
        }}
        onMouseDown={handleMouseDown}
        onMouseMove={handleMouseMove}
        onMouseUp={handleMouseUp}
        onMouseLeave={handleMouseLeave}
        onWheel={handleWheel}
      >
        <canvas
          ref={canvasRef}
          style={{
            maxWidth: '100%',
            maxHeight: '100%',
            imageRendering: 'pixelated',
          }}
        />
        
        {/* 层信息覆盖 */}
        <Box
          sx={{
            position: 'absolute',
            top: 8,
            left: 8,
            color: 'white',
            textShadow: '0 0 4px rgba(0,0,0,0.8)',
            fontSize: 12,
          }}
        >
          <Typography variant="caption" display="block">
            层: {viewerState.currentSlice + 1} / {viewerState.totalSlices || 1}
          </Typography>
          <Typography variant="caption" display="block">
            窗位: {viewerState.windowLevel} | 窗宽: {viewerState.windowWidth}
          </Typography>
          <Typography variant="caption" display="block">
            缩放: {(viewerState.zoom * 100).toFixed(0)}%
          </Typography>
        </Box>

        {/* 工具提示 */}
        {currentTool === 'window' && (
          <Box
            sx={{
              position: 'absolute',
              bottom: 8,
              left: '50%',
              transform: 'translateX(-50%)',
              backgroundColor: 'rgba(0,0,0,0.7)',
              color: 'white',
              px: 2,
              py: 1,
              borderRadius: 1,
              fontSize: 12,
            }}
          >
            拖动: 上下调整窗位 | 左右调整窗宽
          </Box>
        )}
      </Box>

      {/* 底部工具栏 */}
      <Box
        sx={{
          position: 'absolute',
          bottom: 0,
          left: 0,
          right: 0,
          height: 80,
          backgroundColor: 'rgba(30, 30, 50, 0.95)',
          borderTop: '1px solid rgba(255,255,255,0.1)',
          p: 1,
        }}
      >
        {/* 工具栏 */}
        <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, mb: 1 }}>
          {/* 工具选择 */}
          <Box sx={{ display: 'flex', gap: 0.5, mr: 2 }}>
            {tools.map((tool) => (
              <Tooltip key={tool.mode} title={tool.tooltip}>
                <IconButton
                  size="small"
                  color={currentTool === tool.mode ? 'primary' : 'default'}
                  sx={{
                    backgroundColor: currentTool === tool.mode ? 'rgba(25, 118, 210, 0.2)' : 'transparent',
                    '&:hover': {
                      backgroundColor: currentTool === tool.mode 
                        ? 'rgba(25, 118, 210, 0.3)' 
                        : 'rgba(255,255,255,0.08)',
                    },
                  }}
                  onClick={() => setCurrentTool(tool.mode)}
                >
                  {tool.icon}
                </IconButton>
              </Tooltip>
            ))}
          </Box>

          {/* 窗宽窗位预设 */}
          <Box sx={{ display: 'flex', gap: 0.5, mr: 2 }}>
            {CT_WINDOW_PRESETS.slice(0, 3).map((preset) => (
              <Tooltip key={preset.name} title={`${preset.name} (L:${preset.level}, W:${preset.width})`}>
                <IconButton
                  size="small"
                  sx={{
                    fontSize: 12,
                    color: 'rgba(255,255,255,0.8)',
                    '&:hover': { backgroundColor: 'rgba(255,255,255,0.08)' },
                  }}
                  onClick={() => applyWindowPreset(preset)}
                >
                  {preset.name}
                </IconButton>
              </Tooltip>
            ))}
          </Box>

          {/* 缩放控制 */}
          <Box sx={{ display: 'flex', alignItems: 'center', gap: 0.5 }}>
            <Tooltip title="缩小">
              <IconButton
                size="small"
                onClick={() => {
                  const newZoom = Math.max(0.1, viewerState.zoom * 0.8);
                  onViewerStateChange({ zoom: newZoom });
                }}
              >
                <ZoomOut fontSize="small" />
              </IconButton>
            </Tooltip>
            <Typography variant="caption" sx={{ minWidth: 50, textAlign: 'center', color: 'white' }}>
              {(viewerState.zoom * 100).toFixed(0)}%
            </Typography>
            <Tooltip title="放大">
              <IconButton
                size="small"
                onClick={() => {
                  const newZoom = Math.min(10, viewerState.zoom * 1.2);
                  onViewerStateChange({ zoom: newZoom });
                }}
              >
                <ZoomIn fontSize="small" />
              </IconButton>
            </Tooltip>
          </Box>

          <Box sx={{ flexGrow: 1 }} />

          {/* 重置按钮 */}
          <Tooltip title="重置视图">
            <IconButton size="small" onClick={handleReset}>
              <Restore fontSize="small" />
            </IconButton>
          </Tooltip>
        </Box>

        {/* 层导航 */}
        <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
          <Tooltip title="上一层">
            <IconButton
              size="small"
              disabled={viewerState.currentSlice <= 0}
              onClick={() => {
                onViewerStateChange({ 
                  currentSlice: Math.max(0, viewerState.currentSlice - 1) 
                });
              }}
            >
              <ChevronLeft fontSize="small" />
            </IconButton>
          </Tooltip>

          <Slider
            value={viewerState.currentSlice}
            min={0}
            max={Math.max(0, viewerState.totalSlices - 1)}
            onChange={(_, value) => {
              onViewerStateChange({ currentSlice: value as number });
            }}
            sx={{
              flexGrow: 1,
              color: 'rgba(255,255,255,0.7)',
              '& .MuiSlider-thumb': {
                width: 12,
                height: 12,
              },
              '& .MuiSlider-track': {
                height: 4,
              },
              '& .MuiSlider-rail': {
                height: 4,
                backgroundColor: 'rgba(255,255,255,0.2)',
              },
            }}
          />

          <Tooltip title="下一层">
            <IconButton
              size="small"
              disabled={viewerState.currentSlice >= viewerState.totalSlices - 1}
              onClick={() => {
                onViewerStateChange({ 
                  currentSlice: Math.min(
                    viewerState.totalSlices - 1, 
                    viewerState.currentSlice + 1
                  ) 
                });
              }}
            >
              <ChevronRight fontSize="small" />
            </IconButton>
          </Tooltip>

          <Typography
            variant="caption"
            sx={{ minWidth: 80, textAlign: 'center', color: 'rgba(255,255,255,0.7)' }}
          >
            {viewerState.currentSlice + 1} / {viewerState.totalSlices || 1}
          </Typography>
        </Box>
      </Box>
    </Box>
  );
};

export default MedicalImageViewer;
