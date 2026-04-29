package config

import (
	"log"
	"os"
	"strconv"

	"github.com/spf13/viper"
)

// Config 应用配置
type Config struct {
	Server   ServerConfig
	Database DatabaseConfig
	Redis    RedisConfig
	JWT      JWTConfig
	Python   PythonServiceConfig
	Security SecurityConfig
	Cache    CacheConfig
}

// ServerConfig 服务器配置
type ServerConfig struct {
	Port         int
	Mode         string
	ReadTimeout  int
	WriteTimeout int
}

// DatabaseConfig 数据库配置
type DatabaseConfig struct {
	Host     string
	Port     int
	User     string
	Password string
	DBName   string
	SSLMode  string
}

// RedisConfig Redis配置
type RedisConfig struct {
	Host     string
	Port     int
	Password string
	DB       int
}

// JWTConfig JWT配置
type JWTConfig struct {
	Secret     string
	ExpireTime int // 小时
	Issuer     string
}

// PythonServiceConfig Python服务配置
type PythonServiceConfig struct {
	Host      string
	Port      int
	Timeout   int // 秒
	RetryTimes int
}

// SecurityConfig 安全配置
type SecurityConfig struct {
	EncryptionKey       string
	MinPasswordLength   int
	SessionTimeout      int // 分钟
	MaxLoginAttempts    int
	LockoutDuration     int // 分钟
	EnableHTTPS         bool
	CorsOrigins         []string
}

// CacheConfig 缓存配置
type CacheConfig struct {
	ImageCacheSize      int // MB
	ImageCacheTTL       int // 分钟
	EnableMemoryCache   bool
}

// GlobalConfig 全局配置实例
var GlobalConfig *Config

// InitConfig 初始化配置
func InitConfig() {
	viper.SetConfigName("config")
	viper.SetConfigType("yaml")
	viper.AddConfigPath(".")
	viper.AddConfigPath("./config")
	viper.AddConfigPath("/etc/lung-nodule-detector")

	viper.AutomaticEnv()

	if err := viper.ReadInConfig(); err != nil {
		log.Printf("未找到配置文件，使用环境变量和默认值: %v", err)
	}

	GlobalConfig = &Config{
		Server: ServerConfig{
			Port:         getEnvInt("SERVER_PORT", 8080),
			Mode:         getEnvString("GIN_MODE", "debug"),
			ReadTimeout:  getEnvInt("READ_TIMEOUT", 30),
			WriteTimeout: getEnvInt("WRITE_TIMEOUT", 30),
		},
		Database: DatabaseConfig{
			Host:     getEnvString("DB_HOST", "localhost"),
			Port:     getEnvInt("DB_PORT", 5432),
			User:     getEnvString("DB_USER", "postgres"),
			Password: getEnvString("DB_PASSWORD", "postgres"),
			DBName:   getEnvString("DB_NAME", "lung_nodule"),
			SSLMode:  getEnvString("DB_SSLMODE", "disable"),
		},
		Redis: RedisConfig{
			Host:     getEnvString("REDIS_HOST", "localhost"),
			Port:     getEnvInt("REDIS_PORT", 6379),
			Password: getEnvString("REDIS_PASSWORD", ""),
			DB:       getEnvInt("REDIS_DB", 0),
		},
		JWT: JWTConfig{
			Secret:     getEnvString("JWT_SECRET", "your-secret-key-change-in-production"),
			ExpireTime: getEnvInt("JWT_EXPIRE_HOURS", 24),
			Issuer:     getEnvString("JWT_ISSUER", "lung-nodule-detector"),
		},
		Python: PythonServiceConfig{
			Host:       getEnvString("PYTHON_HOST", "localhost"),
			Port:       getEnvInt("PYTHON_PORT", 8000),
			Timeout:    getEnvInt("PYTHON_TIMEOUT", 10),
			RetryTimes: getEnvInt("PYTHON_RETRY", 2),
		},
		Security: SecurityConfig{
			EncryptionKey:     getEnvString("ENCRYPTION_KEY", ""),
			MinPasswordLength: getEnvInt("MIN_PASSWORD_LENGTH", 8),
			SessionTimeout:    getEnvInt("SESSION_TIMEOUT", 60),
			MaxLoginAttempts:  getEnvInt("MAX_LOGIN_ATTEMPTS", 5),
			LockoutDuration:   getEnvInt("LOCKOUT_DURATION", 30),
			EnableHTTPS:       getEnvBool("ENABLE_HTTPS", false),
			CorsOrigins: []string{
				getEnvString("CORS_ORIGIN", "*"),
			},
		},
		Cache: CacheConfig{
			ImageCacheSize:    getEnvInt("IMAGE_CACHE_SIZE", 2048),
			ImageCacheTTL:     getEnvInt("IMAGE_CACHE_TTL", 60),
			EnableMemoryCache: getEnvBool("ENABLE_MEMORY_CACHE", true),
		},
	}

	log.Println("配置初始化完成")
}

func getEnvString(key, defaultValue string) string {
	if value := os.Getenv(key); value != "" {
		return value
	}
	return defaultValue
}

func getEnvInt(key string, defaultValue int) int {
	if value := os.Getenv(key); value != "" {
		if intValue, err := strconv.Atoi(value); err == nil {
			return intValue
		}
	}
	return defaultValue
}

func getEnvBool(key string, defaultValue bool) bool {
	if value := os.Getenv(key); value != "" {
		if boolValue, err := strconv.ParseBool(value); err == nil {
			return boolValue
		}
	}
	return defaultValue
}
