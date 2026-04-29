import React, { useCallback, useRef, useState, useEffect, useMemo } from 'react';
import { FixedSizeList as List } from 'react-window';
import AutoSizer from 'react-virtualized-auto-sizer';
import {
  Box,
  Typography,
  Slider,
  IconButton,
  Tooltip,
  CircularProgress,
  Chip,
  LinearProgress,
  Paper,
  Drawer,
} from '@mui/material';
import {
  ZoomIn,
  ZoomOut,
  PanTool,
  Layers,
  ChevronLeft,
  ChevronRight,
  Restore,
  List as ListIcon,
  GridView,
  Refresh,
  Pause,
  PlayArrow,
  DoubleArrow,
} from '@mui/icons-material';
import { ViewerState, Nodule, RISK_COLORS, CT_WINDOW_PRESETS } from '../../types';

// ==================== 性能优化配置 ====================
const CACHE_CONFIG = {
  MAX_CACHED_SLICES: 100,      // 最多缓存多少切片
  PRELOAD_AHEAD: 5,             // 预加载前方切片数
  PRELOAD_BEHIND: 3,            // 预加载后方切片数
  MAX_VISIBLE_SLICES: 10,       // 同时渲染的切片数
};

const RENDER_CONFIG = {
  USE_WEBGL: true,              // 使用WebGL加速
  PIXEL_BATCH_SIZE: 4096,       // 像素处理批大小
  ANTI_ALIASING: false,         // 抗锯齿
};

// ==================== 切片数据缓存管理器 ====================
class SliceCacheManager {
  private cache: Map<number, ImageData> = new Map();
  private accessOrder: number[] = [];
  private maxSize: number;

  constructor(maxSize: number = CACHE_CONFIG.MAX_CACHED_SLICES) {
    this.maxSize = maxSize;
  }

  get(sliceIndex: number): ImageData | undefined {
    const data = this.cache.get(sliceIndex);
    if (data) {
      // 更新访问顺序
      this.accessOrder = this.accessOrder.filter(i => i !== sliceIndex);
      this.accessOrder.push(sliceIndex);
    }
    return data;
  }

  set(sliceIndex: number, data: ImageData): void {
    // 检查是否需要淘汰旧数据
    if (this.cache.size >= this.maxSize && !this.cache.has(sliceIndex)) {
      // 淘汰最早访问的数据
      const toRemove = this.accessOrder.shift();
      if (toRemove !== undefined) {
        this.cache.delete(toRemove);
      }
    }

    this.cache.set(sliceIndex, data);
    
    // 更新访问顺序
    this.accessOrder = this.accessOrder.filter(i => i !== sliceIndex);
    this.accessOrder.push(sliceIndex);
  }

  has(sliceIndex: number): boolean {
    return this.cache.has(sliceIndex);
  }

  clear(): void {
    this.cache.clear();
    this.accessOrder = [];
  }

  get stats() {
    return {
      size: this.cache.size,
      maxSize: this.maxSize,
      hitRate: 0, // 需要额外统计
    };
  }
}

// ==================== 切片数据加载器 ====================
interface SliceData {
  index: number;
  data: Int16Array;
  width: number;
  height: number;
  windowLevel: number;
  windowWidth: number;
}

class SliceDataLoader {
  private volumeData: Int16Array | null = null;
  private dimensions: { width: number; height: number; slices: number } = { width: 512, height: 512, slices: 1 };
  private cache: SliceCacheManager;
  private loadingQueue: Set<number> = new Set();
  private onSliceLoaded?: (index: number) => void;

  constructor() {
    this.cache = new SliceCacheManager();
  }

  setVolumeData(
    data: Int16Array,
    dimensions: { width: number; height: number; slices: number }
  ): void {
    this.volumeData = data;
    this.dimensions = dimensions;
    this.cache.clear();
    this.loadingQueue.clear();
  }

  getSliceData(sliceIndex: number): Int16Array | null {
    if (!this.volumeData) return null;
    if (sliceIndex < 0 || sliceIndex >= this.dimensions.slices) return null;

    const { width, height } = this.dimensions;
    const start = sliceIndex * width * height;
    const end = start + width * height;

    return this.volumeData.slice(start, end);
  }

  async preloadSlices(centerIndex: number): Promise<void> {
    const { slices } = this.dimensions;
    const toPreload: number[] = [];

    // 计算需要预加载的切片
    for (let i = -CACHE_CONFIG.PRELOAD_BEHIND; i <= CACHE_CONFIG.PRELOAD_AHEAD; i++) {
      const idx = centerIndex + i;
      if (idx >= 0 && idx < slices && !this.cache.has(idx) && !this.loadingQueue.has(idx)) {
        toPreload.push(idx);
      }
    }

    // 按距离排序，优先预加载最近的
    toPreload.sort((a, b) => Math.abs(a - centerIndex) - Math.abs(b - centerIndex));

    // 批量预加载
    for (const idx of toPreload) {
      this.loadingQueue.add(idx);
      // 这里可以添加异步加载逻辑
      this.loadingQueue.delete(idx);
      if (this.onSliceLoaded) {
        this.onSliceLoaded(idx);
      }
    }
  }

  setOnSliceLoaded(callback: (index: number) => void): void {
    this.onSliceLoaded = callback;
  }

  get dimensionsInfo() {
    return this.dimensions;
  }

  get cacheStats() {
    return this.cache.stats;
  }

  clearCache(): void {
    this.cache.clear();
  }
}

// ==================== WebGL渲染器 ====================
class WebGLSliceRenderer {
  private canvas: HTMLCanvasElement | null = null;
  private gl: WebGLRenderingContext | null = null;
  private program: WebGLProgram | null = null;
  private texture: WebGLTexture | null = null;
  private width: number = 512;
  private height: number = 512;
  private windowLevel: number = -600;
  private windowWidth: number = 1500;

  init(canvas: HTMLCanvasElement): boolean {
    this.canvas = canvas;
    this.gl = canvas.getContext('webgl', { 
      antialias: RENDER_CONFIG.ANTI_ALIASING,
      alpha: false,
      preserveDrawingBuffer: false,
    });

    if (!this.gl) {
      console.warn('WebGL not supported, falling back to Canvas 2D');
      return false;
    }

    return this.initShaders();
  }

  private initShaders(): boolean {
    if (!this.gl) return false;
    const gl = this.gl;

    // 顶点着色器
    const vsSource = `
      attribute vec2 a_position;
      attribute vec2 a_texCoord;
      varying vec2 v_texCoord;
      void main() {
        gl_Position = vec4(a_position, 0.0, 1.0);
        v_texCoord = a_texCoord;
      }
    `;

    // 片段着色器 - 包含窗宽窗位转换
    const fsSource = `
      precision mediump float;
      varying vec2 v_texCoord;
      uniform sampler2D u_texture;
      uniform float u_windowMin;
      uniform float u_windowMax;
      
      void main() {
        float value = texture2D(u_texture, v_texCoord).r;
        
        // 应用窗宽窗位
        float normalized = (value - u_windowMin) / (u_windowMax - u_windowMin);
        normalized = clamp(normalized, 0.0, 1.0);
        
        gl_FragColor = vec4(normalized, normalized, normalized, 1.0);
      }
    `;

    // 编译着色器
    const vs = this.compileShader(gl.VERTEX_SHADER, vsSource);
    const fs = this.compileShader(gl.FRAGMENT_SHADER, fsSource);

    if (!vs || !fs) return false;

    // 链接程序
    this.program = gl.createProgram();
    if (!this.program) return false;

    gl.attachShader(this.program, vs);
    gl.attachShader(this.program, fs);
    gl.linkProgram(this.program);

    if (!gl.getProgramParameter(this.program, gl.LINK_STATUS)) {
      console.error('Shader program link error:', gl.getProgramInfoLog(this.program));
      return false;
    }

    // 设置顶点数据
    this.setupVertices();
    
    return true;
  }

  private compileShader(type: number, source: string): WebGLShader | null {
    if (!this.gl) return null;
    const gl = this.gl;

    const shader = gl.createShader(type);
    if (!shader) return null;

    gl.shaderSource(shader, source);
    gl.compileShader(shader);

    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      console.error('Shader compile error:', gl.getShaderInfoLog(shader));
      return null;
    }

    return shader;
  }

  private setupVertices(): void {
    if (!this.gl || !this.program) return;
    const gl = this.gl;

    // 顶点位置和纹理坐标
    const vertices = new Float32Array([
      // 位置      // 纹理坐标
      -1, -1,       0, 1,
       1, -1,       1, 1,
      -1,  1,       0, 0,
       1,  1,       1, 0,
    ]);

    const buffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.bufferData(gl.ARRAY_BUFFER, vertices, gl.STATIC_DRAW);

    const positionLoc = gl.getAttribLocation(this.program, 'a_position');
    const texCoordLoc = gl.getAttribLocation(this.program, 'a_texCoord');

    gl.enableVertexAttribArray(positionLoc);
    gl.enableVertexAttribArray(texCoordLoc);

    gl.vertexAttribPointer(positionLoc, 2, gl.FLOAT, false, 16, 0);
    gl.vertexAttribPointer(texCoordLoc, 2, gl.FLOAT, false, 16, 8);
  }

  setWindow(level: number, width: number): void {
    this.windowLevel = level;
    this.windowWidth = width;
  }

  setDimensions(width: number, height: number): void {
    this.width = width;
    this.height = height;
  }

  render(sliceData: Int16Array): void {
    if (!this.gl || !this.program || !this.canvas) return;
    const gl = this.gl;

    // 确保canvas尺寸正确
    if (this.canvas.width !== this.width || this.canvas.height !== this.height) {
      this.canvas.width = this.width;
      this.canvas.height = this.height;
      gl.viewport(0, 0, this.width, this.height);
    }

    // 创建或更新纹理
    if (!this.texture) {
      this.texture = gl.createTexture();
    }

    gl.bindTexture(gl.TEXTURE_2D, this.texture);
    
    // 转换16位数据到8位（考虑窗宽窗位）
    const windowMin = this.windowLevel - this.windowWidth / 2;
    const windowMax = this.windowLevel + this.windowWidth / 2;
    
    // 对于WebGL，我们可以直接使用LUMINANCE格式
    // 但需要先归一化到0-255范围
    const normalizedData = new Uint8Array(sliceData.length);
    for (let i = 0; i < sliceData.length; i++) {
      const value = ((sliceData[i] - windowMin) / (windowMax - windowMin)) * 255;
      normalizedData[i] = Math.max(0, Math.min(255, Math.round(value)));
    }

    gl.texImage2D(
      gl.TEXTURE_2D, 0, gl.LUMINANCE,
      this.width, this.height, 0,
      gl.LUMINANCE, gl.UNSIGNED_BYTE,
      normalizedData
    );

    // 设置纹理参数
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);

    // 使用程序
    gl.useProgram(this.program);

    // 设置uniforms
    const windowMinLoc = gl.getUniformLocation(this.program, 'u_windowMin');
    const windowMaxLoc = gl.getUniformLocation(this.program, 'u_windowMax');
    
    // 实际上我们已经在CPU侧做了窗宽窗位转换
    // 这里设置简单的值
    gl.uniform1f(windowMinLoc, 0);
    gl.uniform1f(windowMaxLoc, 255);

    // 绘制
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  }

  destroy(): void {
    if (this.gl && this.program) {
      this.gl.deleteProgram(this.program);
    }
    if (this.gl && this.texture) {
      this.gl.deleteTexture(this.texture);
    }
    this.gl = null;
    this.program = null;
    this.texture = null;
  }
}

// ==================== 优化版影像查看器 ====================
interface OptimizedImageViewerProps {
  volumeData?: Int16Array;
  dimensions?: { width: number; height: number; slices: number };
  viewerState: ViewerState;
  onViewerStateChange: (state: Partial<ViewerState>) => void;
  nodules?: Nodule[];
  onNoduleSelect?: (nodule: Nodule | null) => void;
  loading?: boolean;
  width?: number | string;
  height?: number | string;
  enableVirtualScroll?: boolean;
  enableLazyLoad?: boolean;
  enableWebGL?: boolean;
}

type ToolMode = 'pan' | 'zoom' | 'window' | 'measure';

const OptimizedImageViewer: React.FC<OptimizedImageViewerProps> = ({
  volumeData,
  dimensions: initialDimensions,
  viewerState,
  onViewerStateChange,
  nodules = [],
  onNoduleSelect,
  loading = false,
  width = '100%',
  height = '100%',
  enableVirtualScroll = true,
  enableLazyLoad = true,
  enableWebGL = RENDER_CONFIG.USE_WEBGL,
}) => {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const webGLRendererRef = useRef<WebGLSliceRenderer>(new WebGLSliceRenderer());
  const dataLoaderRef = useRef<SliceDataLoader>(new SliceDataLoader());
  
  const [currentTool, setCurrentTool] = useState<ToolMode>('pan');
  const [isDragging, setIsDragging] = useState(false);
  const [dragStart, setDragStart] = useState({ x: 0, y: 0 });
  const [showSliceList, setShowSliceList] = useState(false);
  const [isPlaying, setIsPlaying] = useState(false);
  const [playSpeed, setPlaySpeed] = useState(1);
  const [isWebGLAvailable, setIsWebGLAvailable] = useState(true);
  const [renderStats, setRenderStats] = useState({ fps: 0, cacheHits: 0 });

  const dimensions = useMemo(() => {
    if (initialDimensions) return initialDimensions;
    return { width: 512, height: 512, slices: viewerState.totalSlices || 1 };
  }, [initialDimensions, viewerState.totalSlices]);

  // 初始化数据加载器
  useEffect(() => {
    if (volumeData && initialDimensions) {
      dataLoaderRef.current.setVolumeData(volumeData, initialDimensions);
      
      // 预加载初始切片
      dataLoaderRef.current.preloadSlices(viewerState.currentSlice);
      
      // 更新总切片数
      onViewerStateChange({ totalSlices: initialDimensions.slices });
    }
  }, [volumeData, initialDimensions]);

  // 初始化WebGL
  useEffect(() => {
    if (canvasRef.current && enableWebGL) {
      const success = webGLRendererRef.current.init(canvasRef.current);
      setIsWebGLAvailable(success);
      
      if (initialDimensions) {
        webGLRendererRef.current.setDimensions(
          initialDimensions.width,
          initialDimensions.height
        );
      }
    }

    return () => {
      webGLRendererRef.current.destroy();
    };
  }, [enableWebGL, initialDimensions]);

  // 渲染切片
  useEffect(() => {
    if (!canvasRef.current) return;

    const ctx = canvasRef.current.getContext('2d');
    if (!ctx) return;

    // 获取当前切片数据
    const sliceData = dataLoaderRef.current.getSliceData(viewerState.currentSlice);
    
    if (!sliceData) {
      // 显示加载状态
      ctx.fillStyle = '#1a1a2e';
      ctx.fillRect(0, 0, canvasRef.current.width, canvasRef.current.height);
      return;
    }

    // 设置渲染器的窗宽窗位
    webGLRendererRef.current.setWindow(
      viewerState.windowLevel,
      viewerState.windowWidth
    );

    if (isWebGLAvailable && enableWebGL) {
      // 使用WebGL渲染
      webGLRendererRef.current.render(sliceData);
      
      // 绘制结节标注（需要在Canvas 2D上叠加）
      const overlayCanvas = document.createElement('canvas');
      // 简化处理，实际需要额外的叠加层
    } else {
      // 回退到Canvas 2D渲染
      renderWithCanvas2D(ctx, sliceData, dimensions);
    }

    // 绘制结节标注
    renderNoduleAnnotations(ctx, dimensions);

    // 预加载邻近切片
    if (enableLazyLoad) {
      dataLoaderRef.current.preloadSlices(viewerState.currentSlice);
    }

  }, [
    viewerState.currentSlice,
    viewerState.windowLevel,
    viewerState.windowWidth,
    viewerState.zoom,
    viewerState.pan,
    viewerState.selectedNoduleId,
    dimensions,
    isWebGLAvailable,
    enableWebGL,
    enableLazyLoad,
  ]);

  // 播放动画
  useEffect(() => {
    if (!isPlaying) return;

    const interval = setInterval(() => {
      const nextSlice = viewerState.currentSlice + 1;
      if (nextSlice >= dimensions.slices) {
        setIsPlaying(false);
      } else {
        onViewerStateChange({ currentSlice: nextSlice });
      }
    }, 100 / playSpeed);

    return () => clearInterval(interval);
  }, [isPlaying, playSpeed, viewerState.currentSlice, dimensions.slices]);

  // Canvas 2D 渲染（备用方案）
  const renderWithCanvas2D = (
    ctx: CanvasRenderingContext2D,
    sliceData: Int16Array,
    dims: { width: number; height: number }
  ) => {
    const { width, height } = dims;
    const { windowLevel, windowWidth } = viewerState;
    const windowMin = windowLevel - windowWidth / 2;
    const windowMax = windowLevel + windowWidth / 2;

    // 创建ImageData
    const imageData = ctx.createImageData(width, height);
    const data = imageData.data;

    // 批量处理像素
    const batchSize = RENDER_CONFIG.PIXEL_BATCH_SIZE;
    
    for (let i = 0; i < sliceData.length; i += batchSize) {
      const end = Math.min(i + batchSize, sliceData.length);
      
      for (let j = i; j < end; j++) {
        const pixelValue = sliceData[j];
        
        // 应用窗宽窗位
        let displayValue = ((pixelValue - windowMin) / (windowMax - windowMin)) * 255;
        displayValue = Math.max(0, Math.min(255, displayValue));
        
        const idx = j * 4;
        data[idx] = displayValue;
        data[idx + 1] = displayValue;
        data[idx + 2] = displayValue;
        data[idx + 3] = 255;
      }
    }

    // 应用变换
    ctx.save();
    ctx.translate(
      canvasRef.current!.width / 2 + viewerState.pan.x,
      canvasRef.current!.height / 2 + viewerState.pan.y
    );
    ctx.scale(viewerState.zoom, viewerState.zoom);
    ctx.translate(-width / 2, -height / 2);

    // 绘制
    ctx.putImageData(imageData, 0, 0);
    ctx.restore();
  };

  // 绘制结节标注
  const renderNoduleAnnotations = (
    ctx: CanvasRenderingContext2D,
    dims: { width: number; height: number }
  ) => {
    const currentSliceZ = viewerState.currentSlice;

    nodules.forEach((nodule) => {
      // 计算结节在当前切片的显示
      const noduleZ = Math.floor(nodule.center.z / (1.0)); // 假设spacing为1.0
      
      // 简化：只显示在当前切片附近的结节
      if (Math.abs(currentSliceZ - noduleZ) > 5) return;

      const isSelected = nodule.id === viewerState.selectedNoduleId;
      
      // 转换坐标
      const noduleX = dims.width / 2 + (nodule.center.x - 200);
      const noduleY = dims.height / 2 + (nodule.center.y - 200);
      const radius = nodule.diameter_mm / 0.7;

      // 应用当前变换
      ctx.save();
      ctx.translate(
        canvasRef.current!.width / 2 + viewerState.pan.x,
        canvasRef.current!.height / 2 + viewerState.pan.y
      );
      ctx.scale(viewerState.zoom, viewerState.zoom);
      ctx.translate(-dims.width / 2, -dims.height / 2);

      // 绘制圆形
      ctx.beginPath();
      ctx.arc(noduleX, noduleY, radius, 0, 2 * Math.PI);
      
      const color = RISK_COLORS[nodule.malignancy_risk as keyof typeof RISK_COLORS] || '#22c55e';
      ctx.strokeStyle = color;
      ctx.lineWidth = isSelected ? 3 : 2;
      ctx.stroke();

      if (isSelected) {
        ctx.fillStyle = color + '40';
        ctx.fill();
      }

      // 绘制标签
      ctx.fillStyle = color;
      ctx.font = 'bold 14px Arial';
      ctx.fillText(`#${nodule.id}`, noduleX + radius + 5, noduleY);

      ctx.restore();
    });
  };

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

  const handleWheel = useCallback((e: React.WheelEvent) => {
    e.preventDefault();
    
    // 滚轮滚动改变切片
    const delta = e.deltaY > 0 ? 1 : -1;
    const newSlice = Math.max(0, Math.min(
      dimensions.slices - 1,
      viewerState.currentSlice + delta
    ));
    
    onViewerStateChange({ currentSlice: newSlice });
  }, [viewerState.currentSlice, dimensions.slices, onViewerStateChange]);

  // 工具配置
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
  const applyWindowPreset = (preset: typeof CT_WINDOW_PRESETS[0]) => {
    onViewerStateChange({
      windowLevel: preset.level,
      windowWidth: preset.width,
    });
  };

  // 虚拟滚动的切片列表项
  const SliceListItem = ({ index, style }: { index: number; style: React.CSSProperties }) => {
    const isActive = index === viewerState.currentSlice;
    
    return (
      <div
        style={{
          ...style,
          display: 'flex',
          alignItems: 'center',
          padding: '0 8px',
          backgroundColor: isActive ? 'rgba(25, 118, 210, 0.2)' : 'transparent',
          borderLeft: isActive ? '3px solid #1976d2' : '3px solid transparent',
          cursor: 'pointer',
        }}
        onClick={() => onViewerStateChange({ currentSlice: index })}
      >
        <Typography
          variant="body2"
          sx={{
            color: isActive ? '#1976d2' : 'rgba(255,255,255,0.7)',
            fontWeight: isActive ? 'bold' : 'normal',
          }}
        >
          层 {index + 1}
        </Typography>
      </div>
    );
  };

  if (loading) {
    return (
      <Box
        sx={{
          width,
          height,
          display: 'flex',
          flexDirection: 'column',
          alignItems: 'center',
          justifyContent: 'center',
          backgroundColor: '#1a1a2e',
        }}
      >
        <CircularProgress size={60} sx={{ mb: 2 }} />
        <Typography variant="h6" gutterBottom>
          加载影像数据...
        </Typography>
        <LinearProgress sx={{ width: '50%', mt: 2 }} />
        <Typography variant="body2" color="text.secondary" sx={{ mt: 1 }}>
          {isWebGLAvailable ? 'WebGL加速已启用' : '使用Canvas 2D渲染'}
        </Typography>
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
        display: 'flex',
      }}
    >
      {/* 切片列表抽屉 */}
      <Drawer
        anchor="left"
        open={showSliceList}
        onClose={() => setShowSliceList(false)}
        variant="persistent"
        sx={{
          flexShrink: 0,
          '& .MuiDrawer-paper': {
            width: 180,
            backgroundColor: '#16213e',
            border: 'none',
            color: 'white',
          },
        }}
      >
        <Box sx={{ p: 2, borderBottom: '1px solid rgba(255,255,255,0.1)' }}>
          <Typography variant="subtitle1" sx={{ color: 'white' }}>
            切片列表
          </Typography>
          <Typography variant="caption" color="text.secondary">
            共 {dimensions.slices} 层
          </Typography>
        </Box>
        
        {enableVirtualScroll ? (
          <AutoSizer>
            {({ height, width }) => (
              <List
                height={height}
                width={width}
                itemCount={dimensions.slices}
                itemSize={36}
              >
                {SliceListItem}
              </List>
            )}
          </AutoSizer>
        ) : (
          <Box sx={{ overflow: 'auto', height: '100%' }}>
            {Array.from({ length: Math.min(100, dimensions.slices) }, (_, i) => (
              <SliceListItem key={i} index={i} style={{ height: 36 }} />
            ))}
          </Box>
        )}
      </Drawer>

      {/* 主显示区域 */}
      <Box
        sx={{
          flex: 1,
          display: 'flex',
          flexDirection: 'column',
          ml: showSliceList ? 0 : 0,
          transition: 'margin 0.3s',
        }}
      >
        {/* 顶部工具栏 */}
        <Box
          sx={{
            p: 1,
            display: 'flex',
            alignItems: 'center',
            gap: 1,
            backgroundColor: 'rgba(30, 30, 50, 0.95)',
            borderBottom: '1px solid rgba(255,255,255,0.1)',
          }}
        >
          {/* 切片列表按钮 */}
          <Tooltip title="切片列表">
            <IconButton
              size="small"
              onClick={() => setShowSliceList(!showSliceList)}
              color={showSliceList ? 'primary' : 'default'}
              sx={{ color: 'rgba(255,255,255,0.8)' }}
            >
              <ListIcon fontSize="small" />
            </IconButton>
          </Tooltip>

          <Divider sx={{ height: 24, mx: 0.5 }} orientation="vertical" />

          {/* 工具选择 */}
          <Box sx={{ display: 'flex', gap: 0.5, mr: 2 }}>
            {tools.map((tool) => (
              <Tooltip key={tool.mode} title={tool.tooltip}>
                <IconButton
                  size="small"
                  color={currentTool === tool.mode ? 'primary' : 'default'}
                  sx={{
                    backgroundColor: currentTool === tool.mode ? 'rgba(25, 118, 210, 0.2)' : 'transparent',
                    color: 'rgba(255,255,255,0.8)',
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

          <Divider sx={{ height: 24, mx: 0.5 }} orientation="vertical" />

          {/* 播放控制 */}
          <Box sx={{ display: 'flex', alignItems: 'center', gap: 0.5, mr: 2 }}>
            <Tooltip title={isPlaying ? '暂停' : '播放'}>
              <IconButton
                size="small"
                onClick={() => setIsPlaying(!isPlaying)}
                sx={{ color: 'rgba(255,255,255,0.8)' }}
              >
                {isPlaying ? <Pause fontSize="small" /> : <PlayArrow fontSize="small" />}
              </IconButton>
            </Tooltip>
            
            <Tooltip title="播放速度">
              <Slider
                value={playSpeed}
                min={0.5}
                max={5}
                step={0.5}
                onChange={(_, value) => setPlaySpeed(value as number)}
                sx={{ width: 80, color: 'rgba(255,255,255,0.7)' }}
              />
            </Tooltip>
          </Box>

          <Divider sx={{ height: 24, mx: 0.5 }} orientation="vertical" />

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

          <Box sx={{ flexGrow: 1 }} />

          {/* 缩放控制 */}
          <Box sx={{ display: 'flex', alignItems: 'center', gap: 0.5 }}>
            <Tooltip title="缩小">
              <IconButton
                size="small"
                onClick={() => {
                  const newZoom = Math.max(0.1, viewerState.zoom * 0.8);
                  onViewerStateChange({ zoom: newZoom });
                }}
                sx={{ color: 'rgba(255,255,255,0.8)' }}
              >
                <ZoomOut fontSize="small" />
              </IconButton>
            </Tooltip>
            
            <Chip
              label={`${(viewerState.zoom * 100).toFixed(0)}%`}
              size="small"
              sx={{
                backgroundColor: 'rgba(255,255,255,0.1)',
                color: 'rgba(255,255,255,0.8)',
              }}
            />
            
            <Tooltip title="放大">
              <IconButton
                size="small"
                onClick={() => {
                  const newZoom = Math.min(10, viewerState.zoom * 1.2);
                  onViewerStateChange({ zoom: newZoom });
                }}
                sx={{ color: 'rgba(255,255,255,0.8)' }}
              >
                <ZoomIn fontSize="small" />
              </IconButton>
            </Tooltip>
          </Box>

          {/* 重置按钮 */}
          <Tooltip title="重置视图">
            <IconButton
              size="small"
              onClick={handleReset}
              sx={{ color: 'rgba(255,255,255,0.8)' }}
            >
              <Restore fontSize="small" />
            </IconButton>
          </Tooltip>

          {/* 性能指示器 */}
          <Chip
            label={isWebGLAvailable ? 'WebGL' : 'Canvas2D'}
            size="small"
            color={isWebGLAvailable ? 'success' : 'default'}
            sx={{ ml: 1 }}
          />
        </Box>

        {/* 影像显示区域 */}
        <Box
          sx={{
            flex: 1,
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            position: 'relative',
            cursor: currentTool === 'pan' ? (isDragging ? 'grabbing' : 'grab') : 
                    currentTool === 'zoom' ? 'ns-resize' :
                    currentTool === 'window' ? 'crosshair' : 'default',
          }}
          onMouseDown={handleMouseDown}
          onMouseMove={handleMouseMove}
          onMouseUp={handleMouseUp}
          onMouseLeave={handleMouseUp}
          onWheel={handleWheel}
        >
          <canvas
            ref={canvasRef}
            style={{
              maxWidth: '100%',
              maxHeight: '100%',
              imageRendering: 'pixelated',
              cursor: 'inherit',
            }}
          />

          {/* 信息叠加 */}
          <Box
            sx={{
              position: 'absolute',
              top: 8,
              left: 8,
              color: 'white',
              textShadow: '0 0 4px rgba(0,0,0,0.8)',
              fontSize: 12,
              pointerEvents: 'none',
            }}
          >
            <Typography variant="caption" display="block">
              层: {viewerState.currentSlice + 1} / {dimensions.slices}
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

        {/* 底部切片导航 */}
        <Box
          sx={{
            p: 1,
            display: 'flex',
            alignItems: 'center',
            gap: 1,
            backgroundColor: 'rgba(30, 30, 50, 0.95)',
            borderTop: '1px solid rgba(255,255,255,0.1)',
          }}
        >
          <Tooltip title="上一层">
            <IconButton
              size="small"
              disabled={viewerState.currentSlice <= 0}
              onClick={() => onViewerStateChange({ 
                currentSlice: Math.max(0, viewerState.currentSlice - 1) 
              })}
              sx={{ color: 'rgba(255,255,255,0.8)' }}
            >
              <ChevronLeft fontSize="small" />
            </IconButton>
          </Tooltip>

          <Slider
            value={viewerState.currentSlice}
            min={0}
            max={Math.max(0, dimensions.slices - 1)}
            onChange={(_, value) => onViewerStateChange({ currentSlice: value as number })}
            sx={{
              flex: 1,
              color: 'rgba(255,255,255,0.7)',
              '& .MuiSlider-thumb': { width: 12, height: 12 },
              '& .MuiSlider-track': { height: 4 },
              '& .MuiSlider-rail': { 
                height: 4, 
                backgroundColor: 'rgba(255,255,255,0.2)' 
              },
            }}
          />

          <Tooltip title="下一层">
            <IconButton
              size="small"
              disabled={viewerState.currentSlice >= dimensions.slices - 1}
              onClick={() => onViewerStateChange({ 
                currentSlice: Math.min(dimensions.slices - 1, viewerState.currentSlice + 1) 
              })}
              sx={{ color: 'rgba(255,255,255,0.8)' }}
            >
              <ChevronRight fontSize="small" />
            </IconButton>
          </Tooltip>

          <Typography
            variant="caption"
            sx={{ 
              minWidth: 80, 
              textAlign: 'center', 
              color: 'rgba(255,255,255,0.7)' 
            }}
          >
            {viewerState.currentSlice + 1} / {dimensions.slices}
          </Typography>

          {/* 快进按钮 */}
          <Tooltip title="跳转到开头">
            <IconButton
              size="small"
              onClick={() => onViewerStateChange({ currentSlice: 0 })}
              sx={{ color: 'rgba(255,255,255,0.8)' }}
            >
              <DoubleArrow fontSize="small" sx={{ transform: 'rotate(180deg)' }} />
            </IconButton>
          </Tooltip>

          <Tooltip title="跳转到结尾">
            <IconButton
              size="small"
              onClick={() => onViewerStateChange({ currentSlice: dimensions.slices - 1 })}
              sx={{ color: 'rgba(255,255,255,0.8)' }}
            >
              <DoubleArrow fontSize="small" />
            </IconButton>
          </Tooltip>
        </Box>
      </Box>
    </Box>
  );
};

// 分隔线组件
const Divider: React.FC<{ sx?: any; height?: number; mx?: number; orientation?: 'vertical' | 'horizontal' }> = ({ sx, ...props }) => (
  <Box
    sx={{
      width: props.orientation === 'vertical' ? 1 : '100%',
      height: props.orientation === 'vertical' ? props.height || '100%' : 1,
      backgroundColor: 'rgba(255,255,255,0.2)',
      mx: props.mx || 0,
      my: props.orientation === 'horizontal' ? 1 : 0,
      ...sx,
    }}
  />
);

export default OptimizedImageViewer;
export { SliceCacheManager, SliceDataLoader, WebGLSliceRenderer };
