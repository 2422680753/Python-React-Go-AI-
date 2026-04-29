export interface User {
  id: string;
  username: string;
  role: 'admin' | 'doctor' | 'user';
  email?: string;
}

export interface AuthState {
  isAuthenticated: boolean;
  user: User | null;
  accessToken: string | null;
  loading: boolean;
  error: string | null;
}

export interface Nodule {
  id: number;
  center: {
    x: number;
    y: number;
    z: number;
  };
  bbox: {
    x_min: number;
    x_max: number;
    y_min: number;
    y_max: number;
    z_min: number;
    z_max: number;
  };
  volume_mm3: number;
  diameter_mm: number;
  max_confidence: number;
  mean_confidence: number;
  malignancy_risk: '高风险' | '中高风险' | '中等风险' | '低风险';
}

export interface InferenceResult {
  status: string;
  inference_id: string;
  patient_id: string;
  study_id?: string;
  nodules: Nodule[];
  total_nodules: number;
  inference_time_ms: number;
  model_version: string;
  generated_at: string;
}

export interface StructuredReport {
  report_id: string;
  patient_id: string;
  study_id?: string;
  doctor_id?: string;
  generated_at: string;
  summary: string;
  findings: Finding[];
  recommendations: string[];
  nodules_count: number;
  high_risk_nodules: number;
  medium_risk_nodules: number;
  low_risk_nodules: number;
}

export interface Finding {
  序号: number;
  位置: string;
  大小: string;
  体积: string;
  恶性风险: string;
  置信度: string;
}

export interface Patient {
  patient_id: string;
  patient_name: string;
  age?: number;
  gender?: '男' | '女';
  study_count: number;
  last_study?: string;
  studies?: Study[];
}

export interface Study {
  study_id: string;
  date: string;
  nodule_count: number;
  status: '待诊断' | '已诊断' | '已报告';
  inference_id?: string;
  report_id?: string;
}

export interface ImageSlice {
  index: number;
  imageData: ArrayBuffer;
  width: number;
  height: number;
  windowLevel: number;
  windowWidth: number;
}

export interface ViewerState {
  currentPatientId: string | null;
  currentStudyId: string | null;
  currentSlice: number;
  totalSlices: number;
  windowLevel: number;
  windowWidth: number;
  zoom: number;
  pan: { x: number; y: number };
  selectedNoduleId: number | null;
  isLoading: boolean;
  viewMode: 'axial' | 'sagittal' | 'coronal' | '3d';
}

export interface AppNotification {
  id: string;
  type: 'success' | 'error' | 'warning' | 'info';
  message: string;
  timestamp: number;
}

export interface UploadState {
  files: UploadFile[];
  uploading: boolean;
  progress: number;
  error: string | null;
}

export interface UploadFile {
  id: string;
  name: string;
  size: number;
  type: string;
  progress: number;
  status: 'pending' | 'uploading' | 'success' | 'error';
  error?: string;
}

export interface AuditLog {
  id: string;
  timestamp: string;
  user_id: string;
  action: string;
  resource: string;
  ip_address: string;
  success: boolean;
}

export interface SystemStatus {
  server_status: string;
  cache_status: string;
  python_service: string;
  model_status: string;
  uptime: string;
}

// API响应类型

export interface ApiResponse<T = any> {
  code: number;
  message: string;
  data?: T;
  total?: number;
}

export interface LoginResponse extends ApiResponse {
  access_token: string;
  token_type: string;
  expires_in: number;
  user: User;
}

export interface InferenceResponse extends ApiResponse {
  inference_id: string;
  patient_id: string;
  study_id?: string;
  nodules: Nodule[];
  total_nodules: number;
  inference_time_ms: number;
  model_version: string;
  generated_at: string;
}

export interface ReportResponse extends ApiResponse {
  report_id: string;
  patient_id: string;
  study_id?: string;
  doctor_id?: string;
  generated_at: string;
  summary: string;
  findings: Finding[];
  recommendations: string[];
  nodules_count: number;
  high_risk_nodules: number;
  medium_risk_nodules: number;
  low_risk_nodules: number;
}

// 工具类型

export type RiskLevel = '高风险' | '中高风险' | '中等风险' | '低风险';

export const RISK_COLORS: Record<RiskLevel, string> = {
  '高风险': '#ef4444',
  '中高风险': '#f97316',
  '中等风险': '#eab308',
  '低风险': '#22c55e',
};

export const RISK_LABELS: Record<RiskLevel, string> = {
  '高风险': '高风险',
  '中高风险': '中高风险',
  '中等风险': '中等风险',
  '低风险': '低风险',
};

export interface WindowPreset {
  name: string;
  level: number;
  width: number;
}

export const CT_WINDOW_PRESETS: WindowPreset[] = [
  { name: '肺窗', level: -600, width: 1500 },
  { name: '纵隔窗', level: 40, width: 400 },
  { name: '骨窗', level: 400, width: 1800 },
  { name: '软组织窗', level: 50, width: 350 },
  { name: '脑窗', level: 40, width: 80 },
];
