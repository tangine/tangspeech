package speech

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestWorkerFailure(t *testing.T) {
	w := NewTranscriber()
	defer w.Close()
	dir := t.TempDir()
	f := filepath.Join(dir, "테스트 음성.wav")
	if err := os.WriteFile(f, []byte("synthetic"), 0600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("TANGOSPEECH_MODEL", "")
	if _, _, err := w.Transcribe(f); err == nil || !strings.Contains(err.Error(), "TANGOSPEECH_MODEL") {
		t.Fatal(err)
	}
	t.Setenv("TANGOSPEECH_MODEL", dir)
	t.Setenv("TANGOSPEECH_PYTHON", filepath.Join(dir, "missing"))
	if _, _, err := w.Transcribe(f); err == nil || !strings.Contains(err.Error(), "TANGOSPEECH_PYTHON") {
		t.Fatal(err)
	}
	if _, _, err := w.Transcribe(dir); err == nil {
		t.Fatal("accepted directory")
	}
	w.Close()
}
