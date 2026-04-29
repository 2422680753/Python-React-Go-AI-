import { useState, useEffect, useRef, useCallback, useMemo } from 'react';

// ==================== 类型定义 ====================

export interface SliceData {
  index: number;
  width: number;
  height: number;
  pixelData: Uint8Array | null;
  windowLevel: number;
  windowWidth: number;
  isLoaded: boolean;
  isProcessing: boolean;
  loadTime: number;
}

export interface DecodeTask {
  type: 'decode' | 'preprocess' | 'window';
  sliceIndex: number;
  rawData?: ArrayBuffer;
  width?: number;
  height?: number;
  windowLevel?: number;
  windowWidth?: number;
}

export interface DecodeResult {
  type: 'decodeComplete' | 'preprocessComplete' | 'windowComplete';
  sliceIndex: number;
  pixelData?: ArrayBuffer;
  width?: number;
  height?: number;
  error?: string;
}

export interface PreloadConfig {
  preloadAhead: number;      // 预加载前方切片数
  preloadBehind: number;     // 预加载后方切片数
  maxConcurrentDecodes: number; // 最大并发解码数
  cacheSize: number;         // 缓存大小（切片数）
  priorityBoost: number;     // 当前切片优先级加成
}

// ==================== 默认配置 ====================

const DEFAULT_PRELOAD_CONFIG: PreloadConfig = {
  preloadAhead: 8,
  preloadBehind: 3,
  maxConcurrentDecodes: 4,
  cacheSize: 50,
  priorityBoost: 10,
};

// ==================== Web Worker 管理类 ====================

class SliceDecoderWorker {
  private worker: Worker | null = null;
  private pendingTasks: Map<number, (result: DecodeResult) => void> = new Map();
  private taskIdCounter: number = 0;
  private isInitialized: boolean = false;

  constructor() {
    this.initWorker();
  }

  private initWorker(): void {
    try {
      // 创建内联Worker
      const workerCode = `
        // Web Worker 代码 - 处理切片解码和预处理
        
        // HU值到像素值的转换
        function applyWindowLevel(
          rawData: Int16Array,
          width: number,
          height: number,
          windowLevel: number,
          windowWidth: number
        ): Uint8Array {
          const windowMin = windowLevel - windowWidth / 2;
          const windowMax = windowLevel + windowWidth / 2;
          
          const pixelData = new Uint8Array(width * height * 4); // RGBA
          
          for (let i = 0; i < width * height; i++) {
            const huValue = rawData[i];
            
            // 应用窗宽窗位
            let normalized = (huValue - windowMin) / (windowMax - windowMin);
            normalized = Math.max(0, Math.min(1, normalized));
            
            const pixelValue = Math.round(normalized * 255);
            const idx = i * 4;
            
            pixelData[idx] = pixelValue;     // R
            pixelData[idx + 1] = pixelValue; // G
            pixelData[idx + 2] = pixelValue; // B
            pixelData[idx + 3] = 255;        // A (完全不透明)
          }
          
          return pixelData;
        }
        
        // 预处理原始数据
        function preprocessRawData(
          rawData: Int16Array,
          width: number,
          height: number
        ): { data: Float32Array; min: number; max: number } {
          // 归一化HU值到[0, 1]范围
          const normalized = new Float32Array(width * height);
          
          let min = Infinity;
          let max = -Infinity;
          
          for (let i = 0; i < width * height; i++) {
            // HU值截断
            let value = rawData[i];
            value = Math.max(-1000, Math.min(400, value));
            
            // 归一化
            normalized[i] = (value + 1000) / 1400;
            
            min = Math.min(min, normalized[i]);
            max = Math.max(max, normalized[i]);
          }
          
          return { data: normalized, min, max };
        }
        
        // 解码DICOM原始数据（简化版）
        function decodeDicomData(
          rawBuffer: ArrayBuffer,
          width: number,
          height: number
        ): Int16Array {
          // 假设输入是原始16位数据
          return new Int16Array(rawBuffer);
        }
        
        // 消息处理
        self.onmessage = function(e: MessageEvent) {
          const task = e.data as DecodeTask;
          
          try {
            switch (task.type) {
              case 'decode': {
                // 解码并应用窗宽窗位
                if (!task.rawData || !task.width || !task.height) {
                  throw new Error('Invalid decode parameters');
                }
                
                const rawData = new Int16Array(task.rawData);
                const windowLevel = task.windowLevel ?? -600;
                const windowWidth = task.windowWidth ?? 1500;
                
                const pixelData = applyWindowLevel(
                  rawData,
                  task.width,
                  task.height,
                  windowLevel,
                  windowWidth
                );
                
                self.postMessage({
                  type: 'decodeComplete',
                  sliceIndex: task.sliceIndex,
                  pixelData: pixelData.buffer,
                  width: task.width,
                  height: task.height,
                }, [pixelData.buffer]);
                break;
              }
              
              case 'preprocess': {
                // 仅预处理（不归一化到像素）
                if (!task.rawData || !task.width || !task.height) {
                  throw new Error('Invalid preprocess parameters');
                }
                
                const rawData = new Int16Array(task.rawData);
                const result = preprocessRawData(rawData, task.width, task.height);
                
                self.postMessage({
                  type: 'preprocessComplete',
                  sliceIndex: task.sliceIndex,
                  pixelData: result.data.buffer,
                  width: task.width,
                  height: task.height,
                }, [result.data.buffer]);
                break;
              }
              
              case 'window': {
                // 应用窗宽窗位（已预处理数据）
                // 这里可以添加更多窗宽窗位处理
                self.postMessage({
                  type: 'windowComplete',
                  sliceIndex: task.sliceIndex,
                });
                break;
              }
            }
          } catch (error) {
            self.postMessage({
              type: 'error',
              sliceIndex: task.sliceIndex,
              error: error instanceof Error ? error.message : 'Unknown error',
            });
          }
        };
      `;
      
      const blob = new Blob([workerCode], { type: 'text/javascript' });
      const workerUrl = URL.createObjectURL(blob);
      this.worker = new Worker(workerUrl);
      
      this.worker.onmessage = this.handleMessage.bind(this);
      this.worker.onerror = this.handleError.bind(this);
      
      this.isInitialized = true;
      console.log('SliceDecoderWorker initialized');
      
    } catch (error) {
      console.warn('Failed to initialize Web Worker, using fallback:', error);
      this.isInitialized = false;
    }
  }

  private handleMessage(e: MessageEvent): void {
    const result = e.data as DecodeResult;
    const callback = this.pendingTasks.get(result.sliceIndex);
    
    if (callback) {
      callback(result);
      this.pendingTasks.delete(result.sliceIndex);
    }
  }

  private handleError(error: ErrorEvent): void {
    console.error('Web Worker error:', error);
  }

  /**
   * 解码切片
   */
  decodeSlice(
    sliceIndex: number,
    rawData: Int16Array,
    width: number,
    height: number,
    windowLevel: number,
    windowWidth: number,
    callback: (result: DecodeResult) => void
  ): void {
    if (!this.isInitialized || !this.worker) {
      // Fallback: 主线程处理
      this.fallbackDecode(sliceIndex, rawData, width, height, windowLevel, windowWidth, callback);
      return;
    }

    this.pendingTasks.set(sliceIndex, callback);

    const task: DecodeTask = {
      type: 'decode',
      sliceIndex,
      rawData: rawData.buffer,
      width,
      height,
      windowLevel,
      windowWidth,
    };

    this.worker.postMessage(task, [rawData.buffer]);
  }

  /**
   * 备用解码方法（主线程）
   */
  private fallbackDecode(
    sliceIndex: number,
    rawData: Int16Array,
    width: number,
    height: number,
    windowLevel: number,
    windowWidth: number,
    callback: (result: DecodeResult) => void
  ): void {
    const windowMin = windowLevel - windowWidth / 2;
    const windowMax = windowLevel + windowWidth / 2;

    const pixelData = new Uint8Array(width * height * 4);

    for (let i = 0; i < width * height; i++) {
      const huValue = rawData[i];
      let normalized = (huValue - windowMin) / (windowMax - windowMin);
      normalized = Math.max(0, Math.min(1, normalized));

      const pixelValue = Math.round(normalized * 255);
      const idx = i * 4;

      pixelData[idx] = pixelValue;
      pixelData[idx + 1] = pixelValue;
      pixelData[idx + 2] = pixelValue;
      pixelData[idx + 3] = 255;
    }

    setTimeout(() => {
      callback({
        type: 'decodeComplete',
        sliceIndex,
        pixelData: pixelData.buffer,
        width,
        height,
      });
    }, 0);
  }

  /**
   * 终止Worker
   */
  terminate(): void {
    if (this.worker) {
      this.worker.terminate();
      this.worker = null;
    }
    this.isInitialized = false;
    this.pendingTasks.clear();
  }
}

// ==================== 切片缓存管理器 ====================

class SliceCacheManager {
  private cache: Map<number, SliceData> = new Map();
  private accessOrder: number[] = [];
  private maxSize: number;

  constructor(maxSize: number = 50) {
    this.maxSize = maxSize;
  }

  get(sliceIndex: number): SliceData | undefined {
    const data = this.cache.get(sliceIndex);
    if (data) {
      // 更新访问顺序
      this.accessOrder = this.accessOrder.filter(i => i !== sliceIndex);
      this.accessOrder.push(sliceIndex);
    }
    return data;
  }

  set(sliceIndex: number, data: SliceData): void {
    // 检查是否需要淘汰
    while (this.cache.size >= this.maxSize && !this.cache.has(sliceIndex)) {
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

  /**
   * 获取需要预加载的切片索引
   */
  getPreloadIndices(
    currentIndex: number,
    totalSlices: number,
    config: PreloadConfig
  ): number[] {
    const indices: number[] = [];

    // 计算优先级：距离当前切片越近优先级越高
    for (let offset = -config.preloadBehind; offset <= config.preloadAhead; offset++) {
      const idx = currentIndex + offset;
      if (idx >= 0 && idx < totalSlices && !this.has(idx)) {
        indices.push(idx);
      }
    }

    // 按距离排序（最近的先加载）
    indices.sort((a, b) => Math.abs(a - currentIndex) - Math.abs(b - currentIndex));

    return indices;
  }

  /**
   * 获取缓存状态
   */
  getStats(): { size: number; maxSize: number; hitRate: number } {
    return {
      size: this.cache.size,
      maxSize: this.maxSize,
      hitRate: 0, // 需要额外统计
    };
  }

  clear(): void {
    this.cache.clear();
    this.accessOrder = [];
  }
}

// ==================== 自定义Hook: useSliceLoader ====================

export interface UseSliceLoaderOptions {
  totalSlices: number;
  initialSlice?: number;
  windowLevel?: number;
  windowWidth?: number;
  config?: Partial<PreloadConfig>;
  onSliceLoaded?: (index: number) => void;
  onError?: (error: Error) => void;
}

export interface UseSliceLoaderReturn {
  currentIndex: number;
  totalSlices: number;
  currentSlice: SliceData | null;
  isLoading: boolean;
  loadSlice: (index: number) => void;
  goToNext: () => void;
  goToPrevious: () => void;
  setWindowLevel: (level: number) => void;
  setWindowWidth: (width: number) => void;
  windowLevel: number;
  windowWidth: number;
  cacheStats: { size: number; maxSize: number };
  preloadQueue: number[];
  provideRawData: (index: number, data: Int16Array, width: number, height: number) => void;
}

/**
 * 切片加载器Hook
 * 功能：
 * 1. Web Worker后台解码
 * 2. 智能预加载
 * 3. LRU缓存管理
 * 4. 窗宽窗位管理
 */
export function useSliceLoader(options: UseSliceLoaderOptions): UseSliceLoaderReturn {
  const {
    totalSlices,
    initialSlice = 0,
    windowLevel: initialWindowLevel = -600,
    windowWidth: initialWindowWidth = 1500,
    config: customConfig,
    onSliceLoaded,
    onError,
  } = options;

  const config = useMemo<PreloadConfig>(
    () => ({ ...DEFAULT_PRELOAD_CONFIG, ...customConfig }),
    [customConfig]
  );

  // 状态
  const [currentIndex, setCurrentIndex] = useState(initialSlice);
  const [windowLevel, setWindowLevelState] = useState(initialWindowLevel);
  const [windowWidth, setWindowWidthState] = useState(initialWindowWidth);
  const [isLoading, setIsLoading] = useState(false);
  const [preloadQueue, setPreloadQueue] = useState<number[]>([]);

  // Refs
  const workerRef = useRef<SliceDecoderWorker | null>(null);
  const cacheRef = useRef<SliceCacheManager>(new SliceCacheManager(config.cacheSize));
  const rawDataCacheRef = useRef<Map<number, { data: Int16Array; width: number; height: number }>>(new Map());
  const pendingDecodesRef = useRef<Set<number>>(new Set());
  const currentIndexRef = useRef(currentIndex);

  // 更新Ref
  useEffect(() => {
    currentIndexRef.current = currentIndex;
  }, [currentIndex]);

  // 初始化Worker
  useEffect(() => {
    workerRef.current = new SliceDecoderWorker();

    return () => {
      if (workerRef.current) {
        workerRef.current.terminate();
      }
    };
  }, []);

  // 提供原始数据
  const provideRawData = useCallback((index: number, data: Int16Array, width: number, height: number) => {
    rawDataCacheRef.current.set(index, { data, width, height });
  }, []);

  // 解码单个切片
  const decodeSlice = useCallback((index: number, priority: boolean = false) => {
    if (!workerRef.current) return;
    if (pendingDecodesRef.current.has(index)) return;

    const rawData = rawDataCacheRef.current.get(index);
    if (!rawData) {
      console.warn(`No raw data for slice ${index}`);
      return;
    }

    // 检查缓存
    const cached = cacheRef.current.get(index);
    if (cached?.isLoaded) {
      return;
    }

    pendingDecodesRef.current.add(index);

    const callback: (result: DecodeResult) => void = (result) => {
      pendingDecodesRef.current.delete(index);

      if (result.type === 'decodeComplete' && result.pixelData) {
        const sliceData: SliceData = {
          index: result.sliceIndex,
          width: result.width || 512,
          height: result.height || 512,
          pixelData: new Uint8Array(result.pixelData),
          windowLevel,
          windowWidth,
          isLoaded: true,
          isProcessing: false,
          loadTime: performance.now(),
        };

        cacheRef.current.set(index, sliceData);

        if (onSliceLoaded) {
          onSliceLoaded(index);
        }

        // 更新预加载队列
        setPreloadQueue(prev => prev.filter(i => i !== index));
      }
    };

    // 解码
    workerRef.current.decodeSlice(
      index,
      rawData.data.slice(), // 创建副本传递给Worker
      rawData.width,
      rawData.height,
      windowLevel,
      windowWidth,
      callback
    );
  }, [windowLevel, windowWidth, onSliceLoaded]);

  // 预加载切片
  const preloadSlices = useCallback(() => {
    const indices = cacheRef.current.getPreloadIndices(
      currentIndexRef.current,
      totalSlices,
      config
    );

    setPreloadQueue(indices);

    // 限制并发解码数
    const toDecode = indices.slice(0, config.maxConcurrentDecodes);
    toDecode.forEach(index => decodeSlice(index, false));
  }, [totalSlices, config, decodeSlice]);

  // 加载指定切片
  const loadSlice = useCallback((index: number) => {
    if (index < 0 || index >= totalSlices) return;

    setCurrentIndex(index);
    setIsLoading(true);

    // 优先解码当前切片
    decodeSlice(index, true);

    // 检查是否已在缓存中
    const cached = cacheRef.current.get(index);
    if (cached?.isLoaded) {
      setIsLoading(false);
    }

    // 触发预加载
    setTimeout(preloadSlices, 0);
  }, [totalSlices, decodeSlice, preloadSlices]);

  // 导航
  const goToNext = useCallback(() => {
    loadSlice(currentIndex + 1);
  }, [currentIndex, loadSlice]);

  const goToPrevious = useCallback(() => {
    loadSlice(currentIndex - 1);
  }, [currentIndex, loadSlice]);

  // 窗宽窗位设置
  const setWindowLevel = useCallback((level: number) => {
    setWindowLevelState(level);
    // 清除缓存（需要重新解码）
    cacheRef.current.clear();
  }, []);

  const setWindowWidth = useCallback((width: number) => {
    setWindowWidthState(width);
    cacheRef.current.clear();
  }, []);

  // 当前切片数据
  const currentSlice = useMemo(() => {
    return cacheRef.current.get(currentIndex) || null;
  }, [currentIndex]);

  // 缓存状态
  const cacheStats = useMemo(() => {
    return cacheRef.current.getStats();
  }, [currentIndex]);

  // 当当前切片加载完成时
  useEffect(() => {
    if (currentSlice?.isLoaded) {
      setIsLoading(false);
    }
  }, [currentSlice]);

  return {
    currentIndex,
    totalSlices,
    currentSlice,
    isLoading,
    loadSlice,
    goToNext,
    goToPrevious,
    setWindowLevel,
    setWindowWidth,
    windowLevel,
    windowWidth,
    cacheStats,
    preloadQueue,
    provideRawData,
  };
}

// ==================== 预加载策略Hook ====================

export interface UseSmartPreloadOptions {
  currentIndex: number;
  totalSlices: number;
  scrollDirection: 'up' | 'down' | 'none';
  scrollSpeed: number;
  preloadAhead?: number;
  preloadBehind?: number;
}

/**
 * 智能预加载Hook
 * 根据滚动方向和速度调整预加载策略
 */
export function useSmartPreload(options: UseSmartPreloadOptions): number[] {
  const {
    currentIndex,
    totalSlices,
    scrollDirection,
    scrollSpeed,
    preloadAhead = 8,
    preloadBehind = 3,
  } = options;

  return useMemo(() => {
    const indices: number[] = [];
    
    // 根据滚动方向调整预加载范围
    let ahead = preloadAhead;
    let behind = preloadBehind;

    // 如果正在快速滚动，增加预加载范围
    if (scrollSpeed > 2) {
      ahead = Math.min(ahead * 2, 20);
      behind = Math.min(behind * 1.5, 8);
    }

    // 根据滚动方向调整
    if (scrollDirection === 'down') {
      // 向下滚动：更多预加载前方
      ahead = Math.round(ahead * 1.5);
    } else if (scrollDirection === 'up') {
      // 向上滚动：更多预加载后方
      const temp = ahead;
      ahead = Math.round(behind * 1.5);
      behind = temp;
    }

    // 计算需要预加载的索引
    for (let offset = -behind; offset <= ahead; offset++) {
      const idx = currentIndex + offset;
      if (idx >= 0 && idx < totalSlices) {
        indices.push(idx);
      }
    }

    // 按优先级排序：距离当前越近优先级越高
    indices.sort((a, b) => Math.abs(a - currentIndex) - Math.abs(b - currentIndex));

    return indices;
  }, [currentIndex, totalSlices, scrollDirection, scrollSpeed, preloadAhead, preloadBehind]);
}

// ==================== 批量数据加载器 ====================

export interface BatchLoaderOptions {
  batchSize: number;
  maxConcurrent: number;
  onProgress?: (loaded: number, total: number) => void;
  onComplete?: () => void;
}

/**
 * 批量数据加载器
 * 用于从后端分批加载切片数据
 */
export class BatchSliceLoader {
  private batchSize: number;
  private maxConcurrent: number;
  private pendingRequests: Map<number, Promise<void>> = new Map();
  private loadedSlices: Set<number> = new Set();
  private onProgress?: (loaded: number, total: number) => void;
  private onComplete?: () => void;

  constructor(options: BatchLoaderOptions) {
    this.batchSize = options.batchSize;
    this.maxConcurrent = options.maxConcurrent;
    this.onProgress = options.onProgress;
    this.onComplete = options.onComplete;
  }

  /**
   * 加载一批切片
   */
  async loadBatch(
    indices: number[],
    loadFn: (index: number) => Promise<{ data: Int16Array; width: number; height: number }>,
    dataCallback: (index: number, data: Int16Array, width: number, height: number) => void
  ): Promise<void> {
    // 分批处理
    for (let i = 0; i < indices.length; i += this.batchSize) {
      const batchIndices = indices.slice(i, i + this.batchSize);
      
      // 并发加载批次内的切片
      const promises = batchIndices.map(async (index) => {
        if (this.loadedSlices.has(index)) return;
        if (this.pendingRequests.has(index)) return;

        try {
          const promise = loadFn(index);
          this.pendingRequests.set(index, promise);
          
          const result = await promise;
          
          dataCallback(index, result.data, result.width, result.height);
          this.loadedSlices.add(index);
          
        } finally {
          this.pendingRequests.delete(index);
        }
      });

      await Promise.all(promises);

      // 更新进度
      if (this.onProgress) {
        this.onProgress(this.loadedSlices.size, indices.length);
      }
    }

    if (this.onComplete) {
      this.onComplete();
    }
  }

  /**
   * 取消所有待处理请求
   */
  cancel(): void {
    this.pendingRequests.clear();
  }

  /**
   * 重置加载器
   */
  reset(): void {
    this.pendingRequests.clear();
    this.loadedSlices.clear();
  }
}

export default {
  SliceDecoderWorker,
  SliceCacheManager,
  useSliceLoader,
  useSmartPreload,
  BatchSliceLoader,
};
