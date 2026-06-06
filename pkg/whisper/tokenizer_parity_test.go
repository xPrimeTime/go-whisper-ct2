package whisper

import (
	"bytes"
	"encoding/json"
	"os/exec"
	"reflect"
	"strconv"
	"testing"
)

type pythonTokenizerResult struct {
	IDs     []uint32 `json:"ids"`
	Decoded string   `json:"decoded"`
}

func loadPythonTokenizerResult(t *testing.T, pythonPath, modelPath, text string) pythonTokenizerResult {
	t.Helper()

	pyCode := `
import json
import sys
from tokenizers import Tokenizer

model_path, text = sys.argv[1], sys.argv[2]
tok = Tokenizer.from_file(model_path + "/tokenizer.json")
enc = tok.encode(text, add_special_tokens=False)
print(json.dumps({"ids": enc.ids, "decoded": tok.decode(enc.ids)}))
`

	cmd := exec.Command(pythonPath, "-c", pyCode, modelPath, text)
	var stdout bytes.Buffer
	var stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		t.Fatalf("python tokenizer failed: %v\nstderr:\n%s", err, stderr.String())
	}

	var result pythonTokenizerResult
	if err := json.Unmarshal(bytes.TrimSpace(stdout.Bytes()), &result); err != nil {
		t.Fatalf("failed to parse python tokenizer result: %v\nstdout:\n%s", err, stdout.String())
	}

	return result
}

func TestTokenizerParityAgainstPython(t *testing.T) {
	pythonPath := requirePythonBench(t)
	model := getTestModel(t)
	modelPath, _ := requireTestAssets(t)

	samples := []string{
		" hello",
		"Hello, world!",
		" it's",
		" cafe",
		"cafe",
		"cafe 123",
		"caf\u00e9",
		"\u041f\u0440\u0438\u0432\u0435\u0442, \u043c\u0438\u0440!",
		"\u4e2d\u6587\u6d4b\u8bd5",
		" spaces   and\tnewlines\n",
	}

	for i, sample := range samples {
		t.Run(strconv.Itoa(i), func(t *testing.T) {
			py := loadPythonTokenizerResult(t, pythonPath, modelPath, sample)
			goIDs, err := model.tokenizeTextDebug(sample)
			if err != nil {
				t.Fatalf("tokenizeTextDebug failed: %v", err)
			}
			if !reflect.DeepEqual(goIDs, py.IDs) {
				t.Fatalf("token IDs mismatch for %q\ngo=%v\npy=%v", sample, goIDs, py.IDs)
			}

			goDecoded, err := model.decodeTokensDebug(goIDs)
			if err != nil {
				t.Fatalf("decodeTokensDebug failed: %v", err)
			}
			if goDecoded != py.Decoded {
				t.Fatalf("decoded text mismatch for %q\ngo=%q\npy=%q", sample, goDecoded, py.Decoded)
			}
		})
	}
}

