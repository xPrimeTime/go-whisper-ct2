package whisper

/*
#include <whisper_ct2.h>
#include <stdlib.h>
*/
import "C"

import "unsafe"

func computeMelFile(path string, nMels int) (rows, cols int, values []float32, err error) {
	cPath := C.CString(path)
	defer C.free(unsafe.Pointer(cPath))

	var cFeatures *C.float
	var cRows C.size_t
	var cCols C.size_t

	err = checkCall(func() C.whisper_error_t {
		return C.whisper_compute_mel_file(
			cPath,
			C.int32_t(nMels),
			&cFeatures,
			&cRows,
			&cCols,
		)
	})
	if err != nil {
		return 0, 0, nil, err
	}
	if cFeatures == nil {
		return 0, 0, nil, ErrInternal
	}
	defer C.whisper_buffer_free(unsafe.Pointer(cFeatures))

	rows = int(cRows)
	cols = int(cCols)
	values = make([]float32, rows*cols)
	copy(values, unsafe.Slice((*float32)(unsafe.Pointer(cFeatures)), rows*cols))
	return rows, cols, values, nil
}
