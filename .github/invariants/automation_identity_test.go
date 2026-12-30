package invariants_test

import (
	"fmt"
	"regexp"
	"strings"
	"testing"

	"github.com/paintedwolf-ai/snib"
	"github.com/paintedwolf-ai/snib/snibtest"
)

const actionsEmail = "41898282+github-actions[bot]@users.noreply.github.com"

// Compare the whole literal so an extra digit before the bot ID cannot pass.
var automationEmail = regexp.MustCompile(`(?i)[a-z0-9_.+%\[\]-]*@[a-z0-9-]+(?:\.[a-z0-9-]+)+`)
var placeholderDomain = regexp.MustCompile(`(?i)(^|\.)(example\.(com|org|net)|invalid|local|example|test)$`)

func checkAutomationFile(r *snib.Run, path, text string) {
	for i, line := range strings.Split(text, "\n") {
		for _, loc := range automationEmail.FindAllStringIndex(line, -1) {
			email := line[loc[0]:loc[1]]
			_, domain, _ := strings.Cut(email, "@")
			// Local smoke tests may use reserved domains in isolated repositories.
			placeholder := strings.HasPrefix(path, ".github/") && placeholderDomain.MatchString(domain)
			if email == actionsEmail || (!placeholder && !strings.EqualFold(domain, "users.noreply.github.com")) {
				continue
			}
			site := snib.InputSite{File: path, Line: i + 1, Column: loc[0] + 1}
			id := snib.ID{Call: "automation", Finding: "unapproved_email", Key: fmt.Sprintf("%s:%d:%d", path, site.Line, site.Column)}
			r.ReportInput(site, id, "Use %s for GitHub Actions commits or a project contact for publication.", actionsEmail)
		}
	}
}

func automationIdentity(roots ...string) snib.Invariant {
	return snib.Invariant{
		Name:    "automation-identity",
		Anchors: []snib.Anchor{snib.Dir(".github/workflows")},
		Claim:   "Workflows must avoid placeholder domains and only the Actions bot may use a GitHub noreply address in automation.",
		Check: func(r *snib.Run) {
			for _, root := range roots {
				for _, file := range r.Tree(root, ".yml", ".yaml", ".sh", ".bash", ".py", ".js", ".ts", ".rb", ".toml", ".json") {
					checkAutomationFile(r, root+"/"+file.Rel, file.Text())
				}
			}
		},
	}
}

func TestAutomationIdentity(t *testing.T) {
	c := snib.Load("../..", snib.Layout{})
	defer c.Close()
	if res := snib.Evaluate(c, automationIdentity(".github", "runner", "train-host")); res.Failed() {
		t.Fatal(res.String())
	}
}

func TestAutomationIdentityEvidence(t *testing.T) {
	const path = ".github/workflows/publish.yaml"
	for _, tc := range []struct {
		email string
		bad   bool
	}{
		{actionsEmail, false}, {"build@example.org", true}, {"build@project.local", true},
		{"build@USERS.NOREPLY.GITHUB.COM", true},
		{"141898282+github-actions[bot]@users.noreply.github.com", true},
	} {
		t.Run(tc.email, func(t *testing.T) {
			c := snibtest.Fixture(t, snib.Layout{}, "", map[string]string{path: "env:\n  EMAIL: '" + tc.email + "'\n"})
			defer c.Close()
			res := snib.Evaluate(c, automationIdentity(".github"))
			if !tc.bad {
				snibtest.Expect(t, res, snibtest.Passes, 0)
				return
			}
			snibtest.Expect(t, res, snibtest.Violates, 1)
			f := res.Violations[0]
			if f.File != path || f.Line != 2 || f.Column != 11 || f.Call != "automation" || f.Name != "unapproved_email" || f.Key != path+":2:11" {
				t.Fatal(f)
			}
		})
	}
}
