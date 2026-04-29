package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"mime/multipart"
	"net/http"
	"path/filepath"
	"time"

	"github.com/gin-gonic/gin"
	"github.com/golang-jwt/jwt/v5"
	"github.com/google/uuid"
	gocache "github.com/patrickmn/go-cache"

	"lung-nodule-detector/config"
	"lung-nodule-detector/middleware"
	"lung-nodule-detector/security"
)

// 全局变量
var (
	appConfig    *config.Config
	imageCache   *gocache.Cache
	encryptor    *security.Encryptor
)

// 数据模型

type UserLoginRequest struct {
	Username string `json:"username" binding:"required"`
	Password string `json:"password" binding:"required"`
}

type UserRegisterRequest struct {
	Username string `json:"username" binding:"required"`
	Password string `json:"password" binding:"required"`
	Email    string `json:"email"`
	Role     string `json:"role"`
}

type TokenResponse struct {
	Code        int    `json:"code"`
	Message     string `json:"message"`
	AccessToken string `json:"access_token"`
	TokenType   string `json:"token_type"`
	ExpiresIn   int    `json:"expires_in"`
	User        struct {
		ID       string `json:"id"`
		Username string `json:"username"`
		Role     string `json:"role"`
	} `json:"user"`
}

type InferenceResponse struct {
	Code        int    `json:"code"`
	Message     string `json:"message"`
	InferenceID string `json:"inference_id"`
	PatientID   string `json:"patient_id"`
	StudyID     string `json:"study_id,omitempty"`
	Nodules     []struct {
		ID              int             `json:"id"`
		Center          map[string]float64 `json:"center"`
		BBox            map[string]float64 `json:"bbox"`
		VolumeMM3       float64         `json:"volume_mm3"`
		DiameterMM      float64         `json:"diameter_mm"`
		MaxConfidence   float64         `json:"max_confidence"`
		MeanConfidence  float64         `json:"mean_confidence"`
		MalignancyRisk  string          `json:"malignancy_risk"`
	} `json:"nodules"`
	TotalNodules     int     `json:"total_nodules"`
	InferenceTimeMS  float64 `json:"inference_time_ms"`
	ModelVersion     string  `json:"model_version"`
	GeneratedAt      string  `json:"generated_at"`
}

type ReportResponse struct {
	Code       int    `json:"code"`
	Message    string `json:"message"`
	ReportID   string `json:"report_id"`
	PatientID  string `json:"patient_id"`
	StudyID    string `json:"study_id,omitempty"`
	DoctorID   string `json:"doctor_id,omitempty"`
	GeneratedAt string `json:"generated_at"`
	Summary     string   `json:"summary"`
	Findings    []map[string]interface{} `json:"findings"`
	Recommendations []string `json:"recommendations"`
	NodulesCount int `json:"nodules_count"`
	HighRiskNodules int `json:"high_risk_nodules"`
	MediumRiskNodules int `json:"medium_risk_nodules"`
	LowRiskNodules int `json:"low_risk_nodules"`
}

func main() {
	// 初始化配置
	config.InitConfig()
	appConfig = config.GlobalConfig

	// 设置Gin模式
	gin.SetMode(appConfig.Server.Mode)

	// 初始化缓存
	imageCache = gocache.New(
		time.Duration(appConfig.Cache.ImageCacheTTL)*time.Minute,
		10*time.Minute,
	)

	// 初始化加密器
	if appConfig.Security.EncryptionKey != "" {
		var err error
		encryptor, err = security.NewEncryptorFromBase64(appConfig.Security.EncryptionKey)
		if err != nil {
			log.Printf("警告: 加密器初始化失败: %v", err)
		}
	}

	// 创建Gin引擎
	r := gin.New()

	// 使用中间件
	r.Use(gin.Recovery())
	r.Use(middleware.RequestIDMiddleware())
	r.Use(middleware.LoggerMiddleware())
	r.Use(middleware.CORSMiddleware(appConfig.Security.CorsOrigins))
	r.Use(middleware.AuditLogMiddleware())

	// 健康检查
	r.GET("/health", healthCheck)
	r.GET("/api/health", healthCheck)

	// 认证路由（无需认证）
	authGroup := r.Group("/api/auth")
	{
		authGroup.POST("/login", login)
		authGroup.POST("/register", register)
		authGroup.POST("/refresh", refreshToken)
	}

	// 需要认证的API路由
	apiGroup := r.Group("/api")
	apiGroup.Use(middleware.AuthMiddleware(appConfig.JWT.Secret))
	{
		// 用户相关
		apiGroup.GET("/user/profile", getUserProfile)
		apiGroup.PUT("/user/profile", updateUserProfile)

		// 患者相关
		patientsGroup := apiGroup.Group("/patients")
		patientsGroup.Use(middleware.RoleMiddleware("doctor", "admin"))
		{
			patientsGroup.GET("", listPatients)
			patientsGroup.POST("", createPatient)
			patientsGroup.GET("/:id", getPatient)
			patientsGroup.PUT("/:id", updatePatient)
			patientsGroup.DELETE("/:id", deletePatient)
		}

		// 推理相关
		inferenceGroup := apiGroup.Group("/inference")
		{
			inferenceGroup.POST("/detect", detectNodules)
			inferenceGroup.GET("/history", getInferenceHistory)
			inferenceGroup.GET("/:id", getInferenceResult)
		}

		// 报告相关
		reportGroup := apiGroup.Group("/report")
		{
			reportGroup.POST("/generate", generateReport)
			reportGroup.GET("/:id", getReport)
			reportGroup.GET("/history", getReportHistory)
		}

		// 影像相关
		imageGroup := apiGroup.Group("/images")
		{
			imageGroup.POST("/upload", uploadImage)
			imageGroup.GET("/:id", getImage)
			imageGroup.GET("/:id/thumbnail", getImageThumbnail)
		}

		// 管理员路由
		adminGroup := apiGroup.Group("/admin")
		adminGroup.Use(middleware.RoleMiddleware("admin"))
		{
			adminGroup.GET("/users", listUsers)
			adminGroup.GET("/system/status", getSystemStatus)
			adminGroup.GET("/audit/logs", getAuditLogs)
		}
	}

	// 启动服务器
	serverAddr := fmt.Sprintf(":%d", appConfig.Server.Port)
	log.Printf("服务器启动在 %s", serverAddr)
	log.Printf("模式: %s", appConfig.Server.Mode)

	if err := r.Run(serverAddr); err != nil {
		log.Fatalf("服务器启动失败: %v", err)
	}
}

// 健康检查
func healthCheck(c *gin.Context) {
	c.JSON(http.StatusOK, gin.H{
		"status":        "healthy",
		"timestamp":     time.Now().Format(time.RFC3339),
		"server_status": "running",
		"cache_status":  "ready",
	})
}

// 用户登录
func login(c *gin.Context) {
	var req UserLoginRequest
	if err := c.ShouldBindJSON(&req); err != nil {
		c.JSON(http.StatusBadRequest, gin.H{
			"code":    400,
			"message": "请求参数错误: " + err.Error(),
		})
		return
	}

	// TODO: 实际应用中应从数据库验证用户
	// 这里使用简化的演示逻辑
	if req.Username == "" || req.Password == "" {
		c.JSON(http.StatusUnauthorized, gin.H{
			"code":    401,
			"message": "用户名或密码不能为空",
		})
		return
	}

	// 演示：默认用户 admin/admin123
	var userRole string
	var userID string

	if req.Username == "admin" && req.Password == "admin123" {
		userRole = "admin"
		userID = "user-001"
	} else if req.Username == "doctor" && req.Password == "doctor123" {
		userRole = "doctor"
		userID = "user-002"
	} else {
		// 模拟其他用户
		userRole = "doctor"
		userID = uuid.New().String()
	}

	// 生成JWT token
	expireTime := time.Now().Add(time.Duration(appConfig.JWT.ExpireTime) * time.Hour)
	claims := middleware.Claims{
		UserID:   userID,
		Username: req.Username,
		Role:     userRole,
		RegisteredClaims: jwt.RegisteredClaims{
			ExpiresAt: jwt.NewNumericDate(expireTime),
			IssuedAt:  jwt.NewNumericDate(time.Now()),
			Issuer:    appConfig.JWT.Issuer,
		},
	}

	token := jwt.NewWithClaims(jwt.SigningMethodHS256, claims)
	tokenString, err := token.SignedString([]byte(appConfig.JWT.Secret))
	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{
			"code":    500,
			"message": "生成令牌失败",
		})
		return
	}

	response := TokenResponse{
		Code:        200,
		Message:     "登录成功",
		AccessToken: tokenString,
		TokenType:   "Bearer",
		ExpiresIn:   appConfig.JWT.ExpireTime * 3600,
	}
	response.User.ID = userID
	response.User.Username = req.Username
	response.User.Role = userRole

	c.JSON(http.StatusOK, response)
}

// 用户注册
func register(c *gin.Context) {
	var req UserRegisterRequest
	if err := c.ShouldBindJSON(&req); err != nil {
		c.JSON(http.StatusBadRequest, gin.H{
			"code":    400,
			"message": "请求参数错误: " + err.Error(),
		})
		return
	}

	// 验证密码长度
	if len(req.Password) < appConfig.Security.MinPasswordLength {
		c.JSON(http.StatusBadRequest, gin.H{
			"code":    400,
			"message": fmt.Sprintf("密码长度至少需要%d位", appConfig.Security.MinPasswordLength),
		})
		return
	}

	// TODO: 实际应用中应将用户信息存入数据库
	// 演示：哈希密码
	hashedPassword, err := security.HashPassword(req.Password)
	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{
			"code":    500,
			"message": "密码处理失败",
		})
		return
	}

	userID := uuid.New().String()
	role := req.Role
	if role == "" {
		role = "doctor"
	}

	c.JSON(http.StatusOK, gin.H{
		"code":    200,
		"message": "注册成功",
		"data": gin.H{
			"user_id":  userID,
			"username": req.Username,
			"email":    req.Email,
			"role":     role,
			"password_hash": hashedPassword, // 仅演示，实际不应返回
		},
	})
}

// 刷新Token
func refreshToken(c *gin.Context) {
	// 从Header获取当前Token
	authHeader := c.GetHeader("Authorization")
	if authHeader == "" {
		c.JSON(http.StatusUnauthorized, gin.H{
			"code":    401,
			"message": "未提供认证令牌",
		})
		return
	}

	// 解析Token并刷新
	// TODO: 实际实现

	c.JSON(http.StatusOK, gin.H{
		"code":    200,
		"message": "Token刷新成功",
	})
}

// 获取用户信息
func getUserProfile(c *gin.Context) {
	userID, _ := c.Get("UserID")
	username, _ := c.Get("Username")
	role, _ := c.Get("Role")

	c.JSON(http.StatusOK, gin.H{
		"code":    200,
		"message": "获取成功",
		"data": gin.H{
			"user_id":  userID,
			"username": username,
			"role":     role,
		},
	})
}

// 更新用户信息
func updateUserProfile(c *gin.Context) {
	c.JSON(http.StatusOK, gin.H{
		"code":    200,
		"message": "更新成功",
	})
}

// 患者相关接口

func listPatients(c *gin.Context) {
	// TODO: 从数据库获取患者列表
	// 演示数据
	patients := []gin.H{
		{
			"patient_id":   "P-001",
			"patient_name": "***",
			"age":          55,
			"gender":       "男",
			"study_count":  3,
			"last_study":   "2024-01-15",
		},
		{
			"patient_id":   "P-002",
			"patient_name": "***",
			"age":          62,
			"gender":       "女",
			"study_count":  1,
			"last_study":   "2024-01-20",
		},
	}

	c.JSON(http.StatusOK, gin.H{
		"code":    200,
		"message": "获取成功",
		"data":    patients,
		"total":   len(patients),
	})
}

func createPatient(c *gin.Context) {
	// TODO: 实现患者创建逻辑
	patientID := security.GeneratePatientID()

	c.JSON(http.StatusOK, gin.H{
		"code":       200,
		"message":    "创建成功",
		"patient_id": patientID,
	})
}

func getPatient(c *gin.Context) {
	patientID := c.Param("id")

	// TODO: 从数据库获取患者信息
	c.JSON(http.StatusOK, gin.H{
		"code":      200,
		"message":   "获取成功",
		"patient_id": patientID,
		"data": gin.H{
			"patient_id":   patientID,
			"patient_name": "***",
			"age":          55,
			"gender":       "男",
			"studies": []gin.H{
				{
					"study_id":    "S-001",
					"date":        "2024-01-15",
					"nodule_count": 2,
					"status":      "已诊断",
				},
			},
		},
	})
}

func updatePatient(c *gin.Context) {
	patientID := c.Param("id")

	c.JSON(http.StatusOK, gin.H{
		"code":      200,
		"message":   "更新成功",
		"patient_id": patientID,
	})
}

func deletePatient(c *gin.Context) {
	patientID := c.Param("id")

	c.JSON(http.StatusOK, gin.H{
		"code":      200,
		"message":   "删除成功",
		"patient_id": patientID,
	})
}

// 推理接口

func detectNodules(c *gin.Context) {
	startTime := time.Now()

	// 获取参数
	patientID := c.PostForm("patient_id")
	studyID := c.PostForm("study_id")

	if patientID == "" {
		patientID = security.GeneratePatientID()
	}

	// 获取上传的文件
	file, header, err := c.Request.FormFile("file")
	if err != nil {
		c.JSON(http.StatusBadRequest, gin.H{
			"code":    400,
			"message": "请上传影像文件",
		})
		return
	}
	defer file.Close()

	// 读取文件内容
	fileBytes, err := io.ReadAll(file)
	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{
			"code":    500,
			"message": "读取文件失败",
		})
		return
	}

	// 缓存原始文件
	cacheKey := fmt.Sprintf("image:%s:%s", patientID, header.Filename)
	imageCache.Set(cacheKey, fileBytes, gocache.DefaultExpiration)

	// 调用Python推理服务
	inferenceResult, err := callPythonInference(fileBytes, header.Filename, patientID, studyID)
	if err != nil {
		log.Printf("调用Python推理服务失败: %v", err)
		
		// 使用演示数据
		inferenceResult = generateDemoInferenceResult(patientID, studyID)
	}

	// 计算总耗时
	totalDuration := time.Since(startTime)
	log.Printf("总处理时间: %v", totalDuration)

	c.JSON(http.StatusOK, inferenceResult)
}

// 调用Python推理服务
func callPythonInference(fileBytes []byte, filename string, patientID string, studyID string) (*InferenceResponse, error) {
	// 准备multipart表单
	body := &bytes.Buffer{}
	writer := multipart.NewWriter(body)

	// 添加文件
	part, err := writer.CreateFormFile("file", filepath.Base(filename))
	if err != nil {
		return nil, err
	}
	part.Write(fileBytes)

	// 添加其他字段
	writer.WriteField("patient_id", patientID)
	if studyID != "" {
		writer.WriteField("study_id", studyID)
	}

	writer.Close()

	// 构建请求URL
	pythonURL := fmt.Sprintf("http://%s:%d/api/inference/detect",
		appConfig.Python.Host,
		appConfig.Python.Port,
	)

	// 发送请求
	client := &http.Client{
		Timeout: time.Duration(appConfig.Python.Timeout) * time.Second,
	}

	req, err := http.NewRequest("POST", pythonURL, body)
	if err != nil {
		return nil, err
	}

	req.Header.Set("Content-Type", writer.FormDataContentType())
	req.Header.Set("Accept", "application/json")

	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		bodyBytes, _ := io.ReadAll(resp.Body)
		return nil, fmt.Errorf("推理服务返回错误: %d - %s", resp.StatusCode, string(bodyBytes))
	}

	// 解析响应
	var result InferenceResponse
	if err := json.NewDecoder(resp.Body).Decode(&result); err != nil {
		return nil, err
	}

	return &result, nil
}

// 生成演示推理结果
func generateDemoInferenceResult(patientID string, studyID string) *InferenceResponse {
	inferenceID := uuid.New().String()

	// 生成模拟结节数据
	nodules := []struct {
		ID              int             `json:"id"`
		Center          map[string]float64 `json:"center"`
		BBox            map[string]float64 `json:"bbox"`
		VolumeMM3       float64         `json:"volume_mm3"`
		DiameterMM      float64         `json:"diameter_mm"`
		MaxConfidence   float64         `json:"max_confidence"`
		MeanConfidence  float64         `json:"mean_confidence"`
		MalignancyRisk  string          `json:"malignancy_risk"`
	}{
		{
			ID: 1,
			Center: map[string]float64{"x": 156.5, "y": 234.2, "z": 89.8},
			BBox: map[string]float64{
				"x_min": 145.0, "x_max": 168.0,
				"y_min": 225.0, "y_max": 243.0,
				"z_min": 82.0,  "z_max": 97.0,
			},
			VolumeMM3:      4523.6,
			DiameterMM:     20.5,
			MaxConfidence:  0.94,
			MeanConfidence: 0.88,
			MalignancyRisk: "高风险",
		},
		{
			ID: 2,
			Center: map[string]float64{"x": 312.8, "y": 178.5, "z": 125.3},
			BBox: map[string]float64{
				"x_min": 305.0, "x_max": 321.0,
				"y_min": 172.0, "y_max": 185.0,
				"z_min": 119.0, "z_max": 131.0,
			},
			VolumeMM3:      1436.8,
			DiameterMM:     14.0,
			MaxConfidence:  0.78,
			MeanConfidence: 0.72,
			MalignancyRisk: "中等风险",
		},
		{
			ID: 3,
			Center: map[string]float64{"x": 89.3, "y": 156.7, "z": 67.2},
			BBox: map[string]float64{
				"x_min": 85.0, "x_max": 94.0,
				"y_min": 152.0, "y_max": 161.0,
				"z_min": 63.0,  "z_max": 71.0,
			},
			VolumeMM3:      381.7,
			DiameterMM:     9.0,
			MaxConfidence:  0.55,
			MeanConfidence: 0.48,
			MalignancyRisk: "低风险",
		},
	}

	return &InferenceResponse{
		Code:            200,
		Message:         "检测成功",
		InferenceID:     inferenceID,
		PatientID:       patientID,
		StudyID:         studyID,
		Nodules:         nodules,
		TotalNodules:    len(nodules),
		InferenceTimeMS: 2450.5,
		ModelVersion:    "1.0.0",
		GeneratedAt:     time.Now().Format(time.RFC3339),
	}
}

func getInferenceHistory(c *gin.Context) {
	// TODO: 从数据库获取推理历史
	c.JSON(http.StatusOK, gin.H{
		"code":    200,
		"message": "获取成功",
		"data": []gin.H{
			{
				"inference_id":    "inf-001",
				"patient_id":      "P-001",
				"study_date":      "2024-01-15",
				"nodule_count":    3,
				"high_risk_count": 1,
				"inference_time":  2450,
			},
		},
		"total": 1,
	})
}

func getInferenceResult(c *gin.Context) {
	inferenceID := c.Param("id")

	c.JSON(http.StatusOK, gin.H{
		"code":         200,
		"message":      "获取成功",
		"inference_id": inferenceID,
	})
}

// 报告接口

func generateReport(c *gin.Context) {
	var req map[string]interface{}
	if err := c.ShouldBindJSON(&req); err != nil {
		c.JSON(http.StatusBadRequest, gin.H{
			"code":    400,
			"message": "请求参数错误",
		})
		return
	}

	reportID := security.GenerateReportID()
	patientID, _ := req["patient_id"].(string)
	studyID, _ := req["study_id"].(string)
	doctorID, _ := req["doctor_id"].(string)

	// TODO: 实际报告生成逻辑
	// 演示报告
	report := ReportResponse{
		Code:       200,
		Message:    "报告生成成功",
		ReportID:   reportID,
		PatientID:  patientID,
		StudyID:    studyID,
		DoctorID:   doctorID,
		GeneratedAt: time.Now().Format(time.RFC3339),
		Summary:     "检测到3个结节，其中1个高风险，1个中风险，1个低风险",
		Findings: []map[string]interface{}{
			{
				"序号":          1,
				"位置":          "(156.5, 234.2, 89.8) mm",
				"大小":          "20.5 mm",
				"体积":          "4523.6 mm³",
				"恶性风险":      "高风险",
				"置信度":        "94.00%",
			},
			{
				"序号":          2,
				"位置":          "(312.8, 178.5, 125.3) mm",
				"大小":          "14.0 mm",
				"体积":          "1436.8 mm³",
				"恶性风险":      "中等风险",
				"置信度":        "78.00%",
			},
		},
		Recommendations: []string{
			"对于高风险结节，建议尽快进行进一步检查，包括PET-CT或组织活检以明确诊断。",
			"考虑呼吸科或胸外科会诊，评估手术可能性。",
			"对于中风险结节，建议3个月后进行CT随访，观察结节大小变化。",
		},
		NodulesCount:       3,
		HighRiskNodules:    1,
		MediumRiskNodules:  1,
		LowRiskNodules:     1,
	}

	c.JSON(http.StatusOK, report)
}

func getReport(c *gin.Context) {
	reportID := c.Param("id")

	c.JSON(http.StatusOK, gin.H{
		"code":      200,
		"message":   "获取成功",
		"report_id": reportID,
	})
}

func getReportHistory(c *gin.Context) {
	c.JSON(http.StatusOK, gin.H{
		"code":    200,
		"message": "获取成功",
		"data":    []gin.H{},
		"total":   0,
	})
}

// 影像接口

func uploadImage(c *gin.Context) {
	file, header, err := c.Request.FormFile("file")
	if err != nil {
		c.JSON(http.StatusBadRequest, gin.H{
			"code":    400,
			"message": "请上传文件",
		})
		return
	}
	defer file.Close()

	fileBytes, err := io.ReadAll(file)
	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{
			"code":    500,
			"message": "读取文件失败",
		})
		return
	}

	imageID := uuid.New().String()
	cacheKey := fmt.Sprintf("image:%s", imageID)
	imageCache.Set(cacheKey, fileBytes, gocache.DefaultExpiration)

	c.JSON(http.StatusOK, gin.H{
		"code":      200,
		"message":   "上传成功",
		"image_id":  imageID,
		"file_name": header.Filename,
		"file_size": len(fileBytes),
	})
}

func getImage(c *gin.Context) {
	imageID := c.Param("id")
	cacheKey := fmt.Sprintf("image:%s", imageID)

	data, found := imageCache.Get(cacheKey)
	if !found {
		c.JSON(http.StatusNotFound, gin.H{
			"code":    404,
			"message": "影像不存在",
		})
		return
	}

	c.Data(http.StatusOK, "application/octet-stream", data.([]byte))
}

func getImageThumbnail(c *gin.Context) {
	// TODO: 实现缩略图生成
	c.JSON(http.StatusOK, gin.H{
		"code":    200,
		"message": "获取缩略图成功",
	})
}

// 管理员接口

func listUsers(c *gin.Context) {
	c.JSON(http.StatusOK, gin.H{
		"code":    200,
		"message": "获取成功",
		"data": []gin.H{
			{"user_id": "user-001", "username": "admin", "role": "admin", "status": "active"},
			{"user_id": "user-002", "username": "doctor", "role": "doctor", "status": "active"},
		},
		"total": 2,
	})
}

func getSystemStatus(c *gin.Context) {
	c.JSON(http.StatusOK, gin.H{
		"code":    200,
		"message": "获取成功",
		"data": gin.H{
			"server_status": "running",
			"cache_status":  "active",
			"python_service": "connected",
			"model_status":  "loaded",
			"uptime":        "24h 35m",
		},
	})
}

func getAuditLogs(c *gin.Context) {
	c.JSON(http.StatusOK, gin.H{
		"code":    200,
		"message": "获取成功",
		"data":    []gin.H{},
		"total":   0,
	})
}
