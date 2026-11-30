# Signing Phloemetry

How to sign the macOS and Windows builds so that Gatekeeper and SmartScreen
accept them. Names in angle brackets are yours to fill in. No password, key or
certificate file belongs in this repository, in a commit, or in a chat.

## macOS: Developer ID and notarisation

Needs a Mac with Xcode command line tools, your "Developer ID Application"
certificate in the login keychain, and a notary profile stored once:

```bash
xcrun notarytool store-credentials <notary-profile> --apple-id <apple-id> --team-id <TEAMID>
```

It asks for an app-specific password (made at account.apple.com) and keeps it
in the keychain. After that no command needs the password.

This recipe was proven on the 0.3.0 app. It signs from the inside out and does
not use `--deep`, which signs nested code in the wrong order for this bundle.
No entitlements file is needed.

```bash
APP="dist/vX.Y.Z/Phloemetry.app"
ID="Developer ID Application: <NAME> (<TEAMID>)"
MAIN="$APP/Contents/MacOS/Phloemetry"

# 1. Clear attributes left by the build.
xattr -cr "$APP"

# 2. Every Mach-O file except the main executable (dylibs, .so files, helpers).
find "$APP" -type f ! -path "$MAIN" -print0 |
  while IFS= read -r -d '' f; do
    if file -b "$f" | grep -q "Mach-O"; then
      codesign --force --timestamp --options runtime --sign "$ID" "$f"
    fi
  done

# 3. Each framework, then the app itself (which signs the main executable).
find "$APP" -type d -name "*.framework" -print0 |
  xargs -0 -n1 codesign --force --timestamp --options runtime --sign "$ID"
codesign --force --timestamp --options runtime --sign "$ID" "$APP"

# 4. Check the signature before sending anything to Apple.
codesign --verify --deep --strict --verbose=2 "$APP"

# 5. Notarise the app and staple the ticket to it.
ditto -c -k --keepParent "$APP" /tmp/Phloemetry.zip
xcrun notarytool submit /tmp/Phloemetry.zip --keychain-profile <notary-profile> --wait
xcrun stapler staple "$APP"

# 6. Build the disk image from the stapled app, then sign, notarise and staple it too.
STAGE=$(mktemp -d); cp -R "$APP" "$STAGE/"; ln -s /Applications "$STAGE/Applications"
DMG="dist/vX.Y.Z/Phloemetry-X.Y.Z-macos-arm64.dmg"
hdiutil create -volname "Phloemetry X.Y.Z" -srcfolder "$STAGE" -ov -format UDZO "$DMG"
codesign --force --timestamp --sign "$ID" "$DMG"
xcrun notarytool submit "$DMG" --keychain-profile <notary-profile> --wait
xcrun stapler staple "$DMG"

# 7. What a user's Mac will say.
spctl -a -t open --context context:primary-signature -v "$DMG"
spctl -a -vv "$APP"
```

If notarisation is rejected, `xcrun notarytool log <submission-id>
--keychain-profile <notary-profile>` lists the files it objected to; an unsigned
Mach-O file missed in step 2 is the usual cause.

The Intel disk image has to be built and signed on an Intel Mac (or the
`macos-15-intel` runner); the steps are the same.

To have the build workflow sign instead of a local Mac, the certificate is
exported as a `.p12`, stored base64-encoded as an Actions secret with its
password, imported into a temporary keychain on the runner, and the notary
credentials are stored as secrets as well (an App Store Connect API key is
better than an app-specific password there). Secrets are not given to pull
requests from forks.

## Windows: Authenticode

What gets signed is `dist/Phloemetry/Phloemetry.exe`, before the folder is
zipped, and the installer too if one is built with Inno Setup. Sign with
SHA-256 and always add an RFC 3161 timestamp, so the signature stays valid
after the certificate expires.

Which steps apply depends on where the signing identity lives. Since June 2023
a publicly trusted code signing key cannot be a file on disk: it is either in
a cloud signing service or on a hardware token.

### A. Azure Artifact Signing (the service formerly called Trusted Signing)

You need an Artifact Signing account, a completed identity validation of type
Public Trust, and a certificate profile of type Public Trust on that account.

1. In the Azure portal, give the identity that will sign the role
   "Artifact Signing Certificate Profile Signer" on the certificate profile:
   your own user for signing by hand, an app registration for the workflow.
2. On a Windows machine install the Windows SDK (for `signtool.exe`), the
   .NET 8 runtime, the Azure CLI, and the Artifact Signing client (NuGet
   package `Microsoft.ArtifactSigning.Client`), which contains the signing
   Dlib, `x64\Azure.CodeSigning.Dlib.dll` in its bin folder. Microsoft renamed
   the service in January 2026 and names have been moving with it, so check
   the Dlib path and the minimum `signtool` version on Microsoft's "signing
   integrations" page for Artifact Signing before the first run.
3. Write a metadata file, `signing.json`. It holds names only, no secret:

   ```json
   {
     "Endpoint": "https://<region>.codesigning.azure.net",
     "CodeSigningAccountName": "<account-name>",
     "CertificateProfileName": "<profile-name>"
   }
   ```

4. Sign in and sign:

   ```powershell
   az login
   signtool sign /v /fd SHA256 /tr "http://timestamp.acs.microsoft.com" /td SHA256 `
     /dlib "<client-bin-folder>\x64\Azure.CodeSigning.Dlib.dll" /dmdf signing.json `
     dist\Phloemetry\Phloemetry.exe
   ```

5. Verify:

   ```powershell
   signtool verify /pa /v dist\Phloemetry\Phloemetry.exe
   ```

   The file's Properties > Digital Signatures tab should show your validated
   name and a timestamp.

#### Signing in the build workflow

`.github/workflows/build.yml` signs `Phloemetry.exe` in the job
`release-windows`, which runs on a tag push and on a manual run ("Run
workflow"). Branch and pull-request builds stay unsigned. The job signs in to
Azure with a short-lived token that GitHub issues for the run (OpenID Connect),
so no password or key is stored anywhere.

The job runs in a GitHub environment named `release`. Azure matches the token
by its subject and cannot match tags by pattern, so a credential tied to a tag
would have to be remade for every release. A job in an environment always
presents the same subject, whatever the tag.

Until the environment has the variable `AZURE_SIGNING_ACCOUNT`, the signing
steps are skipped and the build is unsigned, with a warning on the run. Once it
is set, a signing failure fails the job, so a release never falls back to an
unsigned file.

One-time setup, after the workflow is on `main` (a manual run needs the
workflow on the default branch):

1. Azure, Microsoft Entra ID > App registrations > New registration. Any name,
   for example `phloemetry-github-signing`. Note its Application (client) ID
   and Directory (tenant) ID. Do not create a client secret.
2. Azure, on the certificate profile: Access control (IAM) > Add role
   assignment > "Artifact Signing Certificate Profile Signer", assigned to
   that app registration. The picker lists only users at first, so search for
   the app by name.
3. GitHub, repository Settings > Environments > New environment, named
   `release`. Under "Deployment branches and tags" choose "Selected branches
   and tags" and add the branch `main` and the tag pattern `v*`, so no other
   branch can sign. A required reviewer can be added here if each signing
   should wait for your approval.
4. In that environment add three secrets and three variables:

   | Kind | Name | Value |
   | --- | --- | --- |
   | secret | `AZURE_CLIENT_ID` | the app registration's client ID |
   | secret | `AZURE_TENANT_ID` | the tenant ID |
   | secret | `AZURE_SUBSCRIPTION_ID` | the subscription that holds the signing account |
   | variable | `AZURE_SIGNING_ENDPOINT` | the endpoint of the account's region, for example `https://eus.codesigning.azure.net` |
   | variable | `AZURE_SIGNING_ACCOUNT` | the Artifact Signing account name |
   | variable | `AZURE_SIGNING_PROFILE` | the certificate profile name |

5. GitHub, Actions > build > Run workflow, on `main`. This first run fails at
   "Azure login", which is expected. Open the step "Show the sign-in subject"
   in the `release-windows` job and copy the subject it prints. GitHub's
   documentation says repositories created after 15 July 2026 get a subject
   that carries the numeric owner and repository IDs, and this repository was
   created after that date, so copy the printed text and do not type the
   subject from memory.
6. Azure, add a federated credential to the app registration with that
   subject:

   ```bash
   az ad app federated-credential create --id <client-id> --parameters '{
     "name": "phloemetry-release",
     "issuer": "https://token.actions.githubusercontent.com",
     "subject": "<subject copied from the run>",
     "audiences": ["api://AzureADTokenExchange"]
   }'
   ```

   The portal does the same under Certificates & secrets > Federated
   credentials > Add credential (scenario "GitHub Actions deploying Azure
   resources", entity type Environment, name `release`). Compare the subject
   the portal builds with the copied one and edit it if they differ. Azure
   accepts a wrong subject without complaint and the mismatch shows only as
   a failed login.
7. Run the workflow again. "Verify the signature" should print `Valid`, your
   validated name and a timestamp. The signed zip is attached to the run as
   the artifact `Phloemetry-windows-x64`; unzip it and check Properties >
   Digital Signatures on `Phloemetry.exe`.

After that, every tag push publishes a signed Windows zip. The macOS disk
images the workflow attaches on a tag are still unsigned; replace them with the
locally signed ones as described under "After signing".

If `signtool` answers "Access is denied" with an active profile, check that the
role in step 1 is on the certificate profile for the identity actually signed
in, and that the endpoint region matches the account's region.

### B. A certificate from a certificate authority (OV or EV)

The key is on a USB token or in the authority's cloud service.

- Token: plug it into a Windows machine, install the vendor's driver, and sign
  with the certificate selected by its thumbprint. The token asks for its PIN.

  ```powershell
  signtool sign /v /fd SHA256 /tr "<vendor RFC 3161 timestamp URL>" /td SHA256 `
    /sha1 <certificate-thumbprint> dist\Phloemetry\Phloemetry.exe
  signtool verify /pa /v dist\Phloemetry\Phloemetry.exe
  ```

  A token cannot be used from a hosted GitHub runner, so this is a manual step
  on the zip's contents after the workflow has built them.
- Cloud service (DigiCert KeyLocker, SSL.com eSigner and similar): follow the
  vendor's `signtool` or GitHub Action integration; the credentials go into
  Actions secrets.

### What signing does and does not do on Windows

A valid signature shows your name in the User Account Control and SmartScreen
dialogs in place of "Unknown publisher" and stops most antivirus false
positives. It does not remove the SmartScreen warning on day one: reputation
builds with downloads, for every kind of certificate. Keep signing with the
same identity so the reputation carries from one release to the next.

## After signing

The update check offers whatever file is attached to the latest GitHub release
under the names `Phloemetry-arm64.dmg`, `Phloemetry-x86_64.dmg` and
`Phloemetry-windows-x64.zip`. If the signed files are produced outside the
workflow, upload them to the release under those names
(`gh release upload vX.Y.Z <file> --clobber`).
