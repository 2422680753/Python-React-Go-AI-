import axios, { AxiosInstance, AxiosRequestConfig, AxiosResponse } from 'axios';
import { LoginResponse, InferenceResponse, ReportResponse, ApiResponse, Patient } from '../types';

// API配置
const API_BASE_URL = process.env.REACT_APP_API_URL || 'http://localhost:8080/api';
const PYTHON_API_URL = process.env.REACT_APP_PYTHON_API_URL || 'http://localhost:8000/api';

// 创建axios实例
const apiClient: AxiosInstance = axios.create({
  baseURL: API_BASE_URL,
  timeout: 30000, // 30秒超时
  headers: {
    'Content-Type': 'application/json',
  },
});

// 请求拦截器：添加token
apiClient.interceptors.request.use(
  (config) => {
    const token = localStorage.getItem('access_token');
    if (token) {
      config.headers.Authorization = `Bearer ${token}`;
    }
    
    // 添加请求ID
    const requestId = `req_${Date.now()}_${Math.random().toString(36).substr(2, 9)}`;
    config.headers['X-Request-ID'] = requestId;
    
    return config;
  },
  (error) => {
    return Promise.reject(error);
  }
);

// 响应拦截器：处理token过期
apiClient.interceptors.response.use(
  (response) => {
    return response;
  },
  (error) => {
    if (error.response?.status === 401) {
      // token过期，清除本地存储
      localStorage.removeItem('access_token');
      localStorage.removeItem('user');
      // 刷新页面到登录页
      if (window.location.pathname !== '/login') {
        window.location.href = '/login';
      }
    }
    return Promise.reject(error);
  }
);

// 认证API
export const auth = {
  login: async (credentials: { username: string; password: string }): Promise<LoginResponse> => {
    const response = await apiClient.post('/auth/login', credentials);
    const data = response.data;
    
    // 保存token和用户信息
    if (data.access_token) {
      localStorage.setItem('access_token', data.access_token);
      localStorage.setItem('user', JSON.stringify(data.user));
    }
    
    return data;
  },

  logout: (): void => {
    localStorage.removeItem('access_token');
    localStorage.removeItem('user');
  },

  register: async (userData: { 
    username: string; 
    password: string; 
    email?: string; 
    role?: string 
  }): Promise<ApiResponse> => {
    const response = await apiClient.post('/auth/register', userData);
    return response.data;
  },

  refreshToken: async (): Promise<{ access_token: string }> => {
    const response = await apiClient.post('/auth/refresh');
    const data = response.data;
    
    if (data.access_token) {
      localStorage.setItem('access_token', data.access_token);
    }
    
    return data;
  },

  getCurrentUser: async (): Promise<any> => {
    const response = await apiClient.get('/user/profile');
    return response.data;
  },
};

// 患者API
export const patients = {
  getAll: async (params?: { page?: number; size?: number }): Promise<ApiResponse<Patient[]>> => {
    const response = await apiClient.get('/patients', { params });
    return response.data;
  },

  getById: async (id: string): Promise<ApiResponse<Patient>> => {
    const response = await apiClient.get(`/patients/${id}`);
    return response.data;
  },

  create: async (patientData: Partial<Patient>): Promise<ApiResponse> => {
    const response = await apiClient.post('/patients', patientData);
    return response.data;
  },

  update: async (id: string, patientData: Partial<Patient>): Promise<ApiResponse> => {
    const response = await apiClient.put(`/patients/${id}`, patientData);
    return response.data;
  },

  delete: async (id: string): Promise<ApiResponse> => {
    const response = await apiClient.delete(`/patients/${id}`);
    return response.data;
  },
};

// 推理API
export const inference = {
  detect: async (
    file: File,
    patientId: string,
    studyId?: string,
    onProgress?: (progress: number) => void
  ): Promise<InferenceResponse> => {
    const formData = new FormData();
    formData.append('file', file);
    formData.append('patient_id', patientId);
    if (studyId) {
      formData.append('study_id', studyId);
    }

    const config: AxiosRequestConfig = {
      headers: {
        'Content-Type': 'multipart/form-data',
      },
      timeout: 60000, // 推理超时60秒
      onUploadProgress: (progressEvent) => {
        if (onProgress && progressEvent.total) {
          const percentCompleted = Math.round((progressEvent.loaded * 100) / progressEvent.total);
          onProgress(percentCompleted);
        }
      },
    };

    const response = await apiClient.post('/inference/detect', formData, config);
    return response.data;
  },

  getById: async (id: string): Promise<InferenceResponse> => {
    const response = await apiClient.get(`/inference/${id}`);
    return response.data;
  },

  getHistory: async (params?: { 
    page?: number; 
    size?: number;
    patientId?: string;
  }): Promise<ApiResponse> => {
    const response = await apiClient.get('/inference/history', { params });
    return response.data;
  },
};

// 报告API
export const reports = {
  generate: async (reportData: {
    inference_id: string;
    patient_id: string;
    study_id?: string;
    doctor_id?: string;
    additional_notes?: string;
  }): Promise<ReportResponse> => {
    const response = await apiClient.post('/report/generate', reportData);
    return response.data;
  },

  getById: async (id: string): Promise<ReportResponse> => {
    const response = await apiClient.get(`/report/${id}`);
    return response.data;
  },

  getHistory: async (params?: { 
    page?: number; 
    size?: number;
    patientId?: string;
  }): Promise<ApiResponse> => {
    const response = await apiClient.get('/report/history', { params });
    return response.data;
  },

  downloadPdf: async (id: string): Promise<Blob> => {
    const response = await apiClient.get(`/report/${id}/pdf`, {
      responseType: 'blob',
    });
    return response.data;
  },
};

// 影像API
export const images = {
  upload: async (
    file: File,
    onProgress?: (progress: number) => void
  ): Promise<ApiResponse<{ image_id: string; file_name: string; file_size: number }>> => {
    const formData = new FormData();
    formData.append('file', file);

    const config: AxiosRequestConfig = {
      headers: {
        'Content-Type': 'multipart/form-data',
      },
      onUploadProgress: (progressEvent) => {
        if (onProgress && progressEvent.total) {
          const percentCompleted = Math.round((progressEvent.loaded * 100) / progressEvent.total);
          onProgress(percentCompleted);
        }
      },
    };

    const response = await apiClient.post('/images/upload', formData, config);
    return response.data;
  },

  getById: async (id: string): Promise<Blob> => {
    const response = await apiClient.get(`/images/${id}`, {
      responseType: 'blob',
    });
    return response.data;
  },

  getThumbnail: async (id: string): Promise<Blob> => {
    const response = await apiClient.get(`/images/${id}/thumbnail`, {
      responseType: 'blob',
    });
    return response.data;
  },
};

// 系统管理API
export const admin = {
  getUsers: async (params?: { page?: number; size?: number }): Promise<ApiResponse> => {
    const response = await apiClient.get('/admin/users', { params });
    return response.data;
  },

  getSystemStatus: async (): Promise<ApiResponse> => {
    const response = await apiClient.get('/admin/system/status');
    return response.data;
  },

  getAuditLogs: async (params?: { 
    page?: number; 
    size?: number;
    userId?: string;
    startDate?: string;
    endDate?: string;
  }): Promise<ApiResponse> => {
    const response = await apiClient.get('/admin/audit/logs', { params });
    return response.data;
  },
};

// 健康检查
export const health = {
  check: async (): Promise<{ status: string; timestamp: string }> => {
    const response = await apiClient.get('/health');
    return response.data;
  },
};

// 导出默认API对象
const api = {
  auth,
  patients,
  inference,
  reports,
  images,
  admin,
  health,
  client: apiClient,
};

export default api;
