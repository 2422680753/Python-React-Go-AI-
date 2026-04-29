package middleware

import (
	"bytes"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"github.com/gin-gonic/gin"
	"github.com/golang-jwt/jwt/v5"
	"github.com/google/uuid"
)

// Claims JWT声明
type Claims struct {
	UserID   string `json:"user_id"`
	Username string `json:"username"`
	Role     string `json:"role"`
	jwt.RegisteredClaims
}

// GenerateRequestID 生成请求ID
func GenerateRequestID() string {
	return uuid.New().String()
}

// RequestIDMiddleware 请求ID中间件
func RequestIDMiddleware() gin.HandlerFunc {
	return func(c *gin.Context) {
		requestID := c.GetHeader("X-Request-ID")
		if requestID == "" {
			requestID = GenerateRequestID()
		}
		c.Set("RequestID", requestID)
		c.Header("X-Request-ID", requestID)
		c.Next()
	}
}

// LoggerMiddleware 日志中间件
func LoggerMiddleware() gin.HandlerFunc {
	return func(c *gin.Context) {
		start := time.Now()
		path := c.Request.URL.Path
		query := c.Request.URL.RawQuery

		// 读取请求体（用于日志）
		var bodyBytes []byte
		if c.Request.Body != nil {
			bodyBytes, _ = io.ReadAll(c.Request.Body)
		}
		c.Request.Body = io.NopCloser(bytes.NewBuffer(bodyBytes))

		c.Next()

		// 记录日志
		latency := time.Since(start)
		statusCode := c.Writer.Status()
		clientIP := c.ClientIP()
		userID, _ := c.Get("UserID")
		requestID, _ := c.Get("RequestID")

		// 隐藏敏感信息
		logPath := path
		if strings.Contains(path, "password") || strings.Contains(path, "token") {
			logPath = path + " [sensitive]"
		}

		logMessage := fmt.Sprintf(
			"[HTTP] request_id=%s status=%d latency=%v method=%s path=%s ip=%s user=%v",
			requestID, statusCode, latency, c.Request.Method, logPath, clientIP, userID,
		)

		if statusCode >= 500 {
			fmt.Printf("[ERROR] %s\n", logMessage)
		} else if statusCode >= 400 {
			fmt.Printf("[WARN] %s\n", logMessage)
		} else {
			fmt.Printf("[INFO] %s\n", logMessage)
		}
	}
}

// AuthMiddleware JWT认证中间件
func AuthMiddleware(jwtSecret string) gin.HandlerFunc {
	return func(c *gin.Context) {
		authHeader := c.GetHeader("Authorization")
		if authHeader == "" {
			c.JSON(http.StatusUnauthorized, gin.H{
				"code":    401,
				"message": "未提供认证令牌",
			})
			c.Abort()
			return
		}

		// 解析Bearer token
		parts := strings.SplitN(authHeader, " ", 2)
		if !(len(parts) == 2 && parts[0] == "Bearer") {
			c.JSON(http.StatusUnauthorized, gin.H{
				"code":    401,
				"message": "认证令牌格式错误",
			})
			c.Abort()
			return
		}

		// 解析token
		claims := &Claims{}
		token, err := jwt.ParseWithClaims(parts[1], claims, func(token *jwt.Token) (interface{}, error) {
			if _, ok := token.Method.(*jwt.SigningMethodHMAC); !ok {
				return nil, fmt.Errorf("意外的签名方法: %v", token.Header["alg"])
			}
			return []byte(jwtSecret), nil
		})

		if err != nil {
			c.JSON(http.StatusUnauthorized, gin.H{
				"code":    401,
				"message": "无效的认证令牌: " + err.Error(),
			})
			c.Abort()
			return
		}

		if !token.Valid {
			c.JSON(http.StatusUnauthorized, gin.H{
				"code":    401,
				"message": "认证令牌已过期",
			})
			c.Abort()
			return
		}

		// 将用户信息存入上下文
		c.Set("UserID", claims.UserID)
		c.Set("Username", claims.Username)
		c.Set("Role", claims.Role)

		c.Next()
	}
}

// RoleMiddleware 角色权限中间件
func RoleMiddleware(allowedRoles ...string) gin.HandlerFunc {
	return func(c *gin.Context) {
		role, exists := c.Get("Role")
		if !exists {
			c.JSON(http.StatusForbidden, gin.H{
				"code":    403,
				"message": "缺少角色信息",
			})
			c.Abort()
			return
		}

		// 检查角色是否允许
		roleStr, ok := role.(string)
		if !ok {
			c.JSON(http.StatusForbidden, gin.H{
				"code":    403,
				"message": "角色类型错误",
			})
			c.Abort()
			return
		}

		allowed := false
		for _, allowedRole := range allowedRoles {
			if roleStr == allowedRole {
				allowed = true
				break
			}
		}

		if !allowed {
			c.JSON(http.StatusForbidden, gin.H{
				"code":    403,
				"message": "权限不足",
			})
			c.Abort()
			return
		}

		c.Next()
	}
}

// CORSMiddleware CORS中间件
func CORSMiddleware(allowedOrigins []string) gin.HandlerFunc {
	return func(c *gin.Context) {
		origin := c.Request.Header.Get("Origin")

		// 检查是否允许该源
		allowOrigin := ""
		for _, allowed := range allowedOrigins {
			if allowed == "*" || allowed == origin {
				allowOrigin = origin
				if allowed == "*" {
					allowOrigin = "*"
				}
				break
			}
		}

		if allowOrigin != "" {
			c.Header("Access-Control-Allow-Origin", allowOrigin)
			c.Header("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS")
			c.Header("Access-Control-Allow-Headers", "Origin, Content-Type, Content-Length, Accept-Encoding, X-CSRF-Token, Authorization, X-Request-ID")
			c.Header("Access-Control-Expose-Headers", "Content-Length, Access-Control-Allow-Origin, Access-Control-Allow-Headers, X-Request-ID")
			c.Header("Access-Control-Allow-Credentials", "true")
		}

		// 处理OPTIONS预检请求
		if c.Request.Method == "OPTIONS" {
			c.AbortWithStatus(http.StatusNoContent)
			return
		}

		c.Next()
	}
}

// RateLimitMiddleware 限流中间件（简单实现）
func RateLimitMiddleware(maxRequests int, windowSeconds int) gin.HandlerFunc {
	// 简单的内存存储，生产环境应使用Redis
	type clientData struct {
		count     int
		resetTime time.Time
	}

	clients := make(map[string]*clientData)

	return func(c *gin.Context) {
		clientIP := c.ClientIP()

		now := time.Now()
		data, exists := clients[clientIP]

		if !exists || now.After(data.resetTime) {
			// 新客户端或重置时间已过
			clients[clientIP] = &clientData{
				count:     1,
				resetTime: now.Add(time.Duration(windowSeconds) * time.Second),
			}
		} else {
			data.count++
			if data.count > maxRequests {
				c.JSON(http.StatusTooManyRequests, gin.H{
					"code":    429,
					"message": "请求过于频繁，请稍后再试",
					"retry_after": data.resetTime.Sub(now).Seconds(),
				})
				c.Abort()
				return
			}
		}

		c.Next()
	}
}

// AuditLogMiddleware 审计日志中间件
func AuditLogMiddleware() gin.HandlerFunc {
	return func(c *gin.Context) {
		// 记录请求开始时间
		startTime := time.Now()

		c.Next()

		// 记录审计信息
		duration := time.Since(startTime)
		userID, _ := c.Get("UserID")
		requestID, _ := c.Get("RequestID")
		status := c.Writer.Status()

		// 记录关键操作的审计日志
		path := c.Request.URL.Path
		isSensitiveOperation := false
		operationType := "READ"

		// 检测敏感操作
		if strings.Contains(path, "/api/auth/") {
			isSensitiveOperation = true
			operationType = "AUTH"
		} else if strings.Contains(path, "/api/patients/") && c.Request.Method != "GET" {
			isSensitiveOperation = true
			if c.Request.Method == "POST" {
				operationType = "CREATE"
			} else if c.Request.Method == "PUT" {
				operationType = "UPDATE"
			} else if c.Request.Method == "DELETE" {
				operationType = "DELETE"
			}
		} else if strings.Contains(path, "/api/inference/") {
			isSensitiveOperation = true
			operationType = "INFERENCE"
		} else if strings.Contains(path, "/api/report/") {
			isSensitiveOperation = true
			operationType = "REPORT"
		}

		if isSensitiveOperation {
			auditLog := fmt.Sprintf(
				"[AUDIT] request_id=%v user_id=%v operation=%s path=%s method=%s status=%d duration=%v ip=%s",
				requestID, userID, operationType, path, c.Request.Method, status, duration, c.ClientIP(),
			)
			fmt.Println(auditLog)
		}
	}
}

// OptionalAuthMiddleware 可选认证中间件（允许未登录访问某些接口）
func OptionalAuthMiddleware(jwtSecret string) gin.HandlerFunc {
	return func(c *gin.Context) {
		authHeader := c.GetHeader("Authorization")
		if authHeader == "" {
			c.Next()
			return
		}

		// 尝试解析token
		parts := strings.SplitN(authHeader, " ", 2)
		if !(len(parts) == 2 && parts[0] == "Bearer") {
			c.Next()
			return
		}

		claims := &Claims{}
		token, err := jwt.ParseWithClaims(parts[1], claims, func(token *jwt.Token) (interface{}, error) {
			if _, ok := token.Method.(*jwt.SigningMethodHMAC); !ok {
				return nil, fmt.Errorf("意外的签名方法: %v", token.Header["alg"])
			}
			return []byte(jwtSecret), nil
		})

		if err == nil && token.Valid {
			c.Set("UserID", claims.UserID)
			c.Set("Username", claims.Username)
			c.Set("Role", claims.Role)
		}

		c.Next()
	}
}
