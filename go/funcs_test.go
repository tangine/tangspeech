package speech

import (
	tm "github.com/tangine/tangine/go/pkg/tangine"
	"testing"
)

func TestRequiredPath(t *testing.T) {
	if Transcribe(tm.NewContext(), nil) == nil {
		t.Fatal("missing path accepted")
	}
}
