package whisper

/*
#include <whisper_ct2.h>
#include <stdlib.h>
*/
import "C"

import (
	"runtime"
	"unsafe"
)

func (m *Model) tokenizeTextDebug(text string) ([]uint32, error) {
	if m == nil || m.handle == nil {
		return nil, ErrInvalidArgument
	}

	cText := C.CString(text)
	defer C.free(unsafe.Pointer(cText))

	var cTokens *C.uint32_t
	var cCount C.size_t
	err := checkCall(func() C.whisper_error_t {
		return C.whisper_tokenize_text(m.handle, cText, &cTokens, &cCount)
	})
	runtime.KeepAlive(m)
	if err != nil {
		return nil, err
	}
	defer C.whisper_buffer_free(unsafe.Pointer(cTokens))

	tokens := make([]uint32, int(cCount))
	if cCount > 0 {
		copy(tokens, unsafe.Slice((*uint32)(unsafe.Pointer(cTokens)), int(cCount)))
	}
	return tokens, nil
}

func (m *Model) decodeTokensDebug(tokens []uint32) (string, error) {
	if m == nil || m.handle == nil {
		return "", ErrInvalidArgument
	}

	var cTokens *C.uint32_t
	if len(tokens) > 0 {
		cTokens = (*C.uint32_t)(unsafe.Pointer(&tokens[0]))
	}

	var cText *C.char
	err := checkCall(func() C.whisper_error_t {
		return C.whisper_decode_tokens(m.handle, cTokens, C.size_t(len(tokens)), &cText)
	})
	runtime.KeepAlive(m)
	if err != nil {
		return "", err
	}
	defer C.whisper_string_free(cText)

	return C.GoString(cText), nil
}
