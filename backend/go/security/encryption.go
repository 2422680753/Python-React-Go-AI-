package security

import (
	"bytes"
	"crypto/aes"
	"crypto/cipher"
	"crypto/rand"
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strings"
	"time"

	"golang.org/x/crypto/bcrypt"
	"golang.org/x/crypto/pbkdf2"
)

const (
	// AES-256-GCM参数
	KeySize     = 32  // 256位密钥
	NonceSize   = 12  // GCM推荐nonce大小
	SaltSize    = 16  // salt大小
	Iterations  = 600000 // PBKDF2迭代次数

	// 敏感字段列表
	SensitiveFieldPatientName       = "patient_name"
	SensitiveFieldPatientID         = "patient_id"
	SensitiveFieldIDCard            = "id_card"
	SensitiveFieldPhone             = "phone"
	SensitiveFieldEmail             = "email"
	SensitiveFieldAddress           = "address"
	SensitiveFieldBirthDate         = "birth_date"
	SensitiveFieldMedicalRecordNum  = "medical_record_number"
	SensitiveFieldInsuranceNumber   = "insurance_number"
	SensitiveFieldEmergencyContact  = "emergency_contact"
	SensitiveFieldDiagnosis         = "diagnosis"
	SensitiveFieldTreatmentPlan     = "treatment_plan"
	SensitiveFieldMedication        = "medication"
	SensitiveFieldAllergies         = "allergies"
)

var SensitiveFields = map[string]bool{
	SensitiveFieldPatientName:       true,
	SensitiveFieldPatientID:         true,
	SensitiveFieldIDCard:            true,
	SensitiveFieldPhone:             true,
	SensitiveFieldEmail:             true,
	SensitiveFieldAddress:           true,
	SensitiveFieldBirthDate:         true,
	SensitiveFieldMedicalRecordNum:  true,
	SensitiveFieldInsuranceNumber:   true,
	SensitiveFieldEmergencyContact:  true,
	SensitiveFieldDiagnosis:         true,
	SensitiveFieldTreatmentPlan:     true,
	SensitiveFieldMedication:        true,
	SensitiveFieldAllergies:         true,
}

// Encryptor AES-256-GCM加密器
type Encryptor struct {
	key []byte
}

// NewEncryptor 创建新的加密器
func NewEncryptor(key []byte) (*Encryptor, error) {
	if len(key) != KeySize {
		return nil, fmt.Errorf("密钥长度必须为%d字节", KeySize)
	}
	return &Encryptor{key: key}, nil
}

// NewEncryptorFromBase64 从Base64编码的密钥创建加密器
func NewEncryptorFromBase64(keyString string) (*Encryptor, error) {
	key, err := base64.StdEncoding.DecodeString(keyString)
	if err != nil {
		return nil, fmt.Errorf("解码密钥失败: %v", err)
	}
	return NewEncryptor(key)
}

// GenerateKey 生成新的随机密钥
func GenerateKey() ([]byte, error) {
	key := make([]byte, KeySize)
	if _, err := rand.Read(key); err != nil {
		return nil, fmt.Errorf("生成密钥失败: %v", err)
	}
	return key, nil
}

// GenerateKeyBase64 生成Base64编码的密钥
func GenerateKeyBase64() (string, error) {
	key, err := GenerateKey()
	if err != nil {
		return "", err
	}
	return base64.StdEncoding.EncodeToString(key), nil
}

// Encrypt 加密数据
func (e *Encryptor) Encrypt(plaintext []byte, associatedData []byte) ([]byte, error) {
	block, err := aes.NewCipher(e.key)
	if err != nil {
		return nil, fmt.Errorf("创建AES密码器失败: %v", err)
	}

	gcm, err := cipher.NewGCM(block)
	if err != nil {
		return nil, fmt.Errorf("创建GCM模式失败: %v", err)
	}

	nonce := make([]byte, NonceSize)
	if _, err := rand.Read(nonce); err != nil {
		return nil, fmt.Errorf("生成nonce失败: %v", err)
	}

	ciphertext := gcm.Seal(nonce, nonce, plaintext, associatedData)
	return ciphertext, nil
}

// Decrypt 解密数据
func (e *Encryptor) Decrypt(ciphertext []byte, associatedData []byte) ([]byte, error) {
	if len(ciphertext) < NonceSize {
		return nil, errors.New("密文太短")
	}

	block, err := aes.NewCipher(e.key)
	if err != nil {
		return nil, fmt.Errorf("创建AES密码器失败: %v", err)
	}

	gcm, err := cipher.NewGCM(block)
	if err != nil {
		return nil, fmt.Errorf("创建GCM模式失败: %v", err)
	}

	nonce := ciphertext[:NonceSize]
	actualCiphertext := ciphertext[NonceSize:]

	plaintext, err := gcm.Open(nil, nonce, actualCiphertext, associatedData)
	if err != nil {
		return nil, fmt.Errorf("解密失败: %v", err)
	}

	return plaintext, nil
}

// EncryptString 加密字符串
func (e *Encryptor) EncryptString(plaintext string, associatedData string) (string, error) {
	var adBytes []byte
	if associatedData != "" {
		adBytes = []byte(associatedData)
	}

	ciphertext, err := e.Encrypt([]byte(plaintext), adBytes)
	if err != nil {
		return "", err
	}

	return base64.StdEncoding.EncodeToString(ciphertext), nil
}

// DecryptString 解密字符串
func (e *Encryptor) DecryptString(ciphertextBase64 string, associatedData string) (string, error) {
	ciphertext, err := base64.StdEncoding.DecodeString(ciphertextBase64)
	if err != nil {
		return "", fmt.Errorf("解码密文失败: %v", err)
	}

	var adBytes []byte
	if associatedData != "" {
		adBytes = []byte(associatedData)
	}

	plaintext, err := e.Decrypt(ciphertext, adBytes)
	if err != nil {
		return "", err
	}

	return string(plaintext), nil
}

// EncryptMap 加密map中的敏感字段
func (e *Encryptor) EncryptMap(data map[string]interface{}, patientID string) (map[string]interface{}, error) {
	result := make(map[string]interface{})
	encryptedFields := make([]string, 0)

	for key, value := range data {
		if SensitiveFields[key] {
			associatedData := fmt.Sprintf("%s:%s", patientID, key)
			
			var valueStr string
			switch v := value.(type) {
			case string:
				valueStr = v
			case map[string]interface{}, []interface{}:
				jsonBytes, err := json.Marshal(v)
				if err != nil {
					return nil, err
				}
				valueStr = string(jsonBytes)
			default:
				valueStr = fmt.Sprintf("%v", v)
			}

			encrypted, err := e.EncryptString(valueStr, associatedData)
			if err != nil {
				return nil, err
			}

			result[key] = encrypted
			encryptedFields = append(encryptedFields, key)
		} else {
			result[key] = value
		}
	}

	result["_encryption_meta"] = map[string]interface{}{
		"encrypted_fields": encryptedFields,
		"encryption_time":  time.Now().Format(time.RFC3339),
		"algorithm":        "AES-256-GCM",
	}

	return result, nil
}

// DecryptMap 解密map中的敏感字段
func (e *Encryptor) DecryptMap(data map[string]interface{}, patientID string) (map[string]interface{}, error) {
	result := make(map[string]interface{})
	
	encryptedFieldsMap := make(map[string]bool)
	if meta, ok := data["_encryption_meta"].(map[string]interface{}); ok {
		if fields, ok := meta["encrypted_fields"].([]interface{}); ok {
			for _, f := range fields {
				if field, ok := f.(string); ok {
					encryptedFieldsMap[field] = true
				}
			}
		}
	}

	for key, value := range data {
		if key == "_encryption_meta" {
			continue
		}

		if encryptedFieldsMap[key] {
			associatedData := fmt.Sprintf("%s:%s", patientID, key)
			
			if ciphertext, ok := value.(string); ok {
				decrypted, err := e.DecryptString(ciphertext, associatedData)
				if err != nil {
					result[key] = value
					result[key+"_decryption_error"] = err.Error()
					continue
				}

				// 尝试解析JSON
				var obj interface{}
				if err := json.Unmarshal([]byte(decrypted), &obj); err == nil {
					result[key] = obj
				} else {
					result[key] = decrypted
				}
			} else {
				result[key] = value
			}
		} else {
			result[key] = value
		}
	}

	return result, nil
}

// 密码哈希相关函数

// HashPassword 安全哈希密码
func HashPassword(password string) (string, error) {
	bytes, err := bcrypt.GenerateFromPassword([]byte(password), bcrypt.DefaultCost)
	if err != nil {
		return "", fmt.Errorf("哈希密码失败: %v", err)
	}
	return string(bytes), nil
}

// VerifyPassword 验证密码
func VerifyPassword(password, hash string) bool {
	err := bcrypt.CompareHashAndPassword([]byte(hash), []byte(password))
	return err == nil
}

// 从密码派生密钥

// DeriveKeyFromPassword 从密码派生密钥
func DeriveKeyFromPassword(password string, salt []byte) ([]byte, []byte) {
	if salt == nil {
		salt = make([]byte, SaltSize)
		rand.Read(salt)
	}

	key := pbkdf2.Key([]byte(password), salt, Iterations, KeySize, sha256.New)
	return key, salt
}

// 校验和相关函数

// GenerateChecksum 生成数据校验和
func GenerateChecksum(data []byte) string {
	hash := sha256.Sum256(data)
	return base64.StdEncoding.EncodeToString(hash[:])
}

// VerifyChecksum 验证数据校验和
func VerifyChecksum(data []byte, expectedChecksum string) bool {
	actualChecksum := GenerateChecksum(data)
	return subtleCompare(actualChecksum, expectedChecksum)
}

// subtleCompare 定时安全比较
func subtleCompare(a, b string) bool {
	if len(a) != len(b) {
		return false
	}

	var result byte
	for i := 0; i < len(a); i++ {
		result |= a[i] ^ b[i]
	}

	return result == 0
}

// Token生成器

// GenerateToken 生成安全随机令牌
func GenerateToken(length int) string {
	bytes := make([]byte, length)
	rand.Read(bytes)
	return base64.URLEncoding.WithPadding(base64.NoPadding).EncodeToString(bytes)
}

// GeneratePatientID 生成患者ID（伪匿名化）
func GeneratePatientID() string {
	return fmt.Sprintf("P%s", GenerateToken(12))
}

// GenerateStudyID 生成检查ID
func GenerateStudyID() string {
	return fmt.Sprintf("S%s", GenerateToken(16))
}

// GenerateReportID 生成报告ID
func GenerateReportID() string {
	return fmt.Sprintf("R%s", GenerateToken(20))
}

// 数据脱敏

// MaskSensitiveData 脱敏敏感数据
func MaskSensitiveData(data map[string]interface{}) map[string]interface{} {
	result := make(map[string]interface{})

	for key, value := range data {
		if SensitiveFields[key] {
			if strVal, ok := value.(string); ok {
				result[key] = maskString(strVal, key)
			} else {
				result[key] = "***"
			}
		} else {
			result[key] = value
		}
	}

	return result
}

// maskString 根据字段类型进行不同的脱敏
func maskString(s string, fieldType string) string {
	if len(s) == 0 {
		return s
	}

	switch fieldType {
	case SensitiveFieldPhone:
		// 手机号脱敏：保留前3和后4位
		if len(s) >= 7 {
			return s[:3] + "****" + s[len(s)-4:]
		}
	case SensitiveFieldIDCard:
		// 身份证脱敏：保留前6和后4位
		if len(s) >= 10 {
			return s[:6] + "********" + s[len(s)-4:]
		}
	case SensitiveFieldPatientName:
		// 姓名脱敏：保留姓，名用*代替
		runes := []rune(s)
		if len(runes) > 1 {
			return string(runes[0]) + strings.Repeat("*", len(runes)-1)
		}
	case SensitiveFieldEmail:
		// 邮箱脱敏：保留@前的第一个字符和域名
		parts := strings.SplitN(s, "@", 2)
		if len(parts) == 2 {
			local := parts[0]
			domain := parts[1]
			if len(local) > 1 {
				return string(local[0]) + "***@" + domain
			}
			return "***@" + domain
		}
	}

	// 默认脱敏：显示前1/4和后1/4
	runes := []rune(s)
	n := len(runes)
	if n <= 2 {
		return strings.Repeat("*", n)
	}

	showStart := max(1, n/4)
	showEnd := max(1, n/4)
	maskLen := n - showStart - showEnd

	return string(runes[:showStart]) + strings.Repeat("*", maskLen) + string(runes[n-showEnd:])
}

func max(a, b int) int {
	if a > b {
		return a
	}
	return b
}

// PKCS7填充
func pkcs7Pad(data []byte, blockSize int) []byte {
	padding := blockSize - len(data)%blockSize
	padText := bytes.Repeat([]byte{byte(padding)}, padding)
	return append(data, padText...)
}

func pkcs7Unpad(data []byte) ([]byte, error) {
	if len(data) == 0 {
		return nil, errors.New("数据为空")
	}
	padding := int(data[len(data)-1])
	if padding > len(data) {
		return nil, errors.New("无效的填充")
	}
	for i := len(data) - padding; i < len(data); i++ {
		if int(data[i]) != padding {
			return nil, errors.New("无效的填充")
		}
	}
	return data[:len(data)-padding], nil
}
