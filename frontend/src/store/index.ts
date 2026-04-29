import { configureStore, createSlice, PayloadAction, createAsyncThunk } from '@reduxjs/toolkit';
import { 
  AuthState, 
  User, 
  ViewerState, 
  Nodule, 
  Patient,
  AppNotification
} from '../types';
import api from '../services/api';

// Auth Slice
const initialAuthState: AuthState = {
  isAuthenticated: false,
  user: null,
  accessToken: null,
  loading: false,
  error: null,
};

export const login = createAsyncThunk(
  'auth/login',
  async (credentials: { username: string; password: string }, { rejectWithValue }) => {
    try {
      const response = await api.auth.login(credentials);
      return response;
    } catch (error: any) {
      return rejectWithValue(error.response?.data?.message || '登录失败');
    }
  }
);

export const logout = createAsyncThunk(
  'auth/logout',
  async (_, { dispatch }) => {
    api.auth.logout();
    return null;
  }
);

const authSlice = createSlice({
  name: 'auth',
  initialState: initialAuthState,
  reducers: {
    clearError: (state) => {
      state.error = null;
    },
    setCredentials: (state, action: PayloadAction<{ user: User; token: string }>) => {
      state.user = action.payload.user;
      state.accessToken = action.payload.token;
      state.isAuthenticated = true;
    },
  },
  extraReducers: (builder) => {
    builder
      .addCase(login.pending, (state) => {
        state.loading = true;
        state.error = null;
      })
      .addCase(login.fulfilled, (state, action: PayloadAction<any>) => {
        state.loading = false;
        state.isAuthenticated = true;
        state.user = action.payload.user;
        state.accessToken = action.payload.access_token;
      })
      .addCase(login.rejected, (state, action) => {
        state.loading = false;
        state.error = action.payload as string;
      })
      .addCase(logout.fulfilled, (state) => {
        state.isAuthenticated = false;
        state.user = null;
        state.accessToken = null;
      });
  },
});

// Viewer Slice
const initialViewerState: ViewerState = {
  currentPatientId: null,
  currentStudyId: null,
  currentSlice: 0,
  totalSlices: 0,
  windowLevel: -600,
  windowWidth: 1500,
  zoom: 1,
  pan: { x: 0, y: 0 },
  selectedNoduleId: null,
  isLoading: false,
  viewMode: 'axial',
};

const viewerSlice = createSlice({
  name: 'viewer',
  initialState: initialViewerState,
  reducers: {
    setCurrentPatient: (state, action: PayloadAction<string>) => {
      state.currentPatientId = action.payload;
    },
    setCurrentStudy: (state, action: PayloadAction<string>) => {
      state.currentStudyId = action.payload;
    },
    setCurrentSlice: (state, action: PayloadAction<number>) => {
      state.currentSlice = action.payload;
    },
    setTotalSlices: (state, action: PayloadAction<number>) => {
      state.totalSlices = action.payload;
    },
    setWindow: (state, action: PayloadAction<{ level: number; width: number }>) => {
      state.windowLevel = action.payload.level;
      state.windowWidth = action.payload.width;
    },
    setZoom: (state, action: PayloadAction<number>) => {
      state.zoom = action.payload;
    },
    setPan: (state, action: PayloadAction<{ x: number; y: number }>) => {
      state.pan = action.payload;
    },
    setSelectedNodule: (state, action: PayloadAction<number | null>) => {
      state.selectedNoduleId = action.payload;
    },
    setViewerLoading: (state, action: PayloadAction<boolean>) => {
      state.isLoading = action.payload;
    },
    setViewMode: (state, action: PayloadAction<'axial' | 'sagittal' | 'coronal' | '3d'>) => {
      state.viewMode = action.payload;
    },
    resetViewer: (state) => {
      return { ...initialViewerState };
    },
  },
});

// Notifications Slice
const initialNotificationsState: AppNotification[] = [];

const notificationsSlice = createSlice({
  name: 'notifications',
  initialState: initialNotificationsState,
  reducers: {
    addNotification: (state, action: PayloadAction<Omit<AppNotification, 'id' | 'timestamp'>>) => {
      state.push({
        id: Date.now().toString(),
        timestamp: Date.now(),
        ...action.payload,
      });
    },
    removeNotification: (state, action: PayloadAction<string>) => {
      return state.filter(n => n.id !== action.payload);
    },
    clearNotifications: () => {
      return [];
    },
  },
});

// Patients Slice
interface PatientsState {
  list: Patient[];
  current: Patient | null;
  loading: boolean;
  error: string | null;
}

const initialPatientsState: PatientsState = {
  list: [],
  current: null,
  loading: false,
  error: null,
};

export const fetchPatients = createAsyncThunk(
  'patients/fetchAll',
  async (_, { rejectWithValue }) => {
    try {
      const response = await api.patients.getAll();
      return response.data || [];
    } catch (error: any) {
      return rejectWithValue(error.message || '获取患者列表失败');
    }
  }
);

const patientsSlice = createSlice({
  name: 'patients',
  initialState: initialPatientsState,
  reducers: {
    setCurrentPatient: (state, action: PayloadAction<Patient>) => {
      state.current = action.payload;
    },
  },
  extraReducers: (builder) => {
    builder
      .addCase(fetchPatients.pending, (state) => {
        state.loading = true;
        state.error = null;
      })
      .addCase(fetchPatients.fulfilled, (state, action: PayloadAction<Patient[]>) => {
        state.loading = false;
        state.list = action.payload;
      })
      .addCase(fetchPatients.rejected, (state, action) => {
        state.loading = false;
        state.error = action.payload as string;
      });
  },
});

// 导出actions
export const { 
  clearError, 
  setCredentials 
} = authSlice.actions;

export const {
  setCurrentPatient,
  setCurrentStudy,
  setCurrentSlice,
  setTotalSlices,
  setWindow,
  setZoom,
  setPan,
  setSelectedNodule,
  setViewerLoading,
  setViewMode,
  resetViewer,
} = viewerSlice.actions;

export const {
  addNotification,
  removeNotification,
  clearNotifications,
} = notificationsSlice.actions;

// 配置store
export const store = configureStore({
  reducer: {
    auth: authSlice.reducer,
    viewer: viewerSlice.reducer,
    notifications: notificationsSlice.reducer,
    patients: patientsSlice.reducer,
  },
  devTools: process.env.NODE_ENV !== 'production',
});

export type RootState = ReturnType<typeof store.getState>;
export type AppDispatch = typeof store.dispatch;
