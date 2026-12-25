// The Windows release .exe: installs or upgrades the app in the user's folder, then runs it.
// scripts/package_windows_installer.ps1 fills in the two placeholders and compiles this with the .NET Framework's csc (C# 5).
//
// An upgrade stages the new files in .upgrade\new, moves each replaced file to .upgrade\old and the new one into its place, and
// commits by renaming .upgrade away. Until then every step can be undone, by this run or by the next one after a crash.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using System.Threading;

namespace Launcher {
    class Program {
        const string Tag = "RELEASE_TAG_PLACEHOLDER";
        const string VersionName = ".installed_version";
        const string ManifestName = ".installed_files";
        const string ConfigName = "config.yaml";

        static string appDir, work, staged, old, pythonExe;

        static int Main(string[] args) {
            try {
                appDir = Environment.GetEnvironmentVariable("AI_RESTORE_INSTALL_DIR");
                if (string.IsNullOrWhiteSpace(appDir)) {
                    appDir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "AI-Hybrid-VHS-Audio-Restorer");
                }
                appDir = Path.GetFullPath(appDir);
                work = Path.Combine(appDir, ".upgrade");
                staged = Path.Combine(work, "new");
                old = Path.Combine(work, "old");
                pythonExe = Path.Combine(appDir, ".venv", "Scripts", "python.exe");

                if (Directory.Exists(work) || !FilesCurrent() || !SetupDone()) {
                    int code = Install();
                    if (code != 0) {
                        return Failed("Environment initialization failed with code: " + code + ". Run this installer again to resume.", code, args);
                    }
                }
            } catch (Exception ex) {
                return Failed("Installation error: " + ex.Message, 1, args);
            }
            try {
                return RunApp(args);
            } catch (Exception ex) {
                Console.Error.WriteLine("Execution error: " + ex.Message);
                return 1;
            }
        }

        // A double-clicked installer's window closes with it, so the reason stays up until Enter.
        static int Failed(string message, int code, string[] args) {
            Console.Error.WriteLine(message);
            bool noPause = args.Contains("--no-pause") || !string.IsNullOrEmpty(Environment.GetEnvironmentVariable("AI_RESTORE_NO_PAUSE"));
            if (!noPause && !Console.IsInputRedirected) {
                Console.Error.WriteLine("Press Enter to close.");
                Console.ReadLine();
            }
            return code;
        }

        static string ReadVersion(string path) {
            return File.Exists(path) ? File.ReadAllText(path).Trim() : "";
        }

        static bool FilesCurrent() {
            return ReadVersion(Path.Combine(appDir, VersionName)) == Tag;
        }

        // install_dependencies.ps1 writes this stamp as its last step, so a .venv from another version or from a setup
        // that failed midway is set up again.
        static bool SetupDone() {
            return File.Exists(pythonExe) && ReadVersion(Path.Combine(appDir, ".venv", ".setup_version")) == Tag;
        }

        static int Install() {
            Directory.CreateDirectory(appDir);
            using (TakeLock()) {
                RefuseWhileRunning();
                Undo();
                if (!FilesCurrent()) {
                    Replace();
                }
                return SetupDone() ? 0 : RunSetup();
            }
        }

        static FileStream TakeLock() {
            try {
                return new FileStream(Path.Combine(appDir, ".install.lock"), FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.None, 1, FileOptions.DeleteOnClose);
            } catch (IOException) {
                throw new IOException("another copy of this installer is working in " + appDir + ". Wait for it to finish.");
            }
        }

        // Windows refuses write access to the image of a running process.
        static void RefuseWhileRunning() {
            if (!File.Exists(pythonExe)) {
                return;
            }
            try {
                using (new FileStream(pythonExe, FileMode.Open, FileAccess.ReadWrite, FileShare.ReadWrite)) { }
            } catch (IOException) {
                throw new IOException("the app is running. Let it finish or close it, then run this installer again. Nothing was changed.");
            }
        }

        static void Replace() {
            if (Directory.Exists(Path.Combine(appDir, ".git")) || File.Exists(Path.Combine(appDir, ".git"))) {
                throw new IOException(appDir + " is a git checkout. Update it with git, or move it away. Nothing was changed.");
            }
            Console.WriteLine("Extracting AI Hybrid VHS Audio Restorer (" + Tag + ") to: " + appDir);
            bool configKept;
            try {
                Directory.CreateDirectory(staged);
                byte[] payload = Convert.FromBase64String("BASE64_PAYLOAD_PLACEHOLDER");
                using (ZipArchive bundle = new ZipArchive(new MemoryStream(payload))) {
                    bundle.ExtractToDirectory(staged);
                }
                RefuseOtherFiles();
                List<string> gone = Dropped();
                WriteManifest();
                configKept = KeepEditedConfig();
                Swap(gone);
                Commit();
            } catch (Exception ex) {
                Undo();
                throw new IOException(ex.Message + " The previous files were put back.", ex);
            }
            if (configKept) {
                Console.WriteLine("Your config.yaml was kept. This version's defaults are in config.yaml.new.");
            }
        }

        // A folder the user named may be another program's. The one in the user folder is always the app's, also when an old
        // installer stopped halfway in it and left no version.
        static void RefuseOtherFiles() {
            bool named = !string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable("AI_RESTORE_INSTALL_DIR"));
            if (!named || File.Exists(Path.Combine(appDir, VersionName)) || File.Exists(Path.Combine(appDir, "restore_audio_hybrid.py"))) {
                return;
            }
            string taken = FilesUnder(staged).FirstOrDefault(name => File.Exists(Path.Combine(appDir, name)));
            if (taken != null) {
                throw new IOException(appDir + " holds other files that this app would replace, such as " + taken + ". Choose an empty folder.");
            }
        }

        static List<string> FilesUnder(string root) {
            if (!Directory.Exists(root)) {
                return new List<string>();
            }
            return Directory.GetFiles(root, "*", SearchOption.AllDirectories).Select(path => path.Substring(root.Length + 1)).ToList();
        }

        // The SHA-256 without carriage returns: a package built on Windows can hold CRLF text.
        static string Hash(string path) {
            byte[] data = File.ReadAllBytes(path).Where(value => value != 13).ToArray();
            using (SHA256 sha = SHA256.Create()) {
                return BitConverter.ToString(sha.ComputeHash(data)).Replace("-", "").ToLowerInvariant();
            }
        }

        static void WriteManifest() {
            IEnumerable<string> lines = FilesUnder(staged).Where(name => name != ConfigName).Select(name => Hash(Path.Combine(staged, name)) + " " + name);
            File.WriteAllLines(Path.Combine(staged, ManifestName), lines.ToArray());
        }

        // Files the last version installed that this one no longer ships. One the user changed since stays.
        static List<string> Dropped() {
            List<string> gone = new List<string>();
            string manifest = Path.Combine(appDir, ManifestName);
            foreach (string line in File.Exists(manifest) ? File.ReadAllLines(manifest) : new string[0]) {
                string name = line.Substring(line.IndexOf(' ') + 1);
                string target = Path.Combine(appDir, name);
                if (!File.Exists(Path.Combine(staged, name)) && File.Exists(target) && line == Hash(target) + " " + name) {
                    gone.Add(name);
                }
            }
            return gone;
        }

        // A config.yaml that is not one a release shipped is the user's: it stays, and the new one goes beside it.
        static bool KeepEditedConfig() {
            string mine = Path.Combine(appDir, ConfigName);
            string shipped = Path.Combine(staged, ConfigName);
            if (!File.Exists(mine) || File.ReadAllLines(Path.Combine(staged, ".released_configs")).Contains(Hash(mine))) {
                return false;
            }
            File.Move(shipped, shipped + ".new");
            return true;
        }

        static void MoveInto(string source, string target) {
            Directory.CreateDirectory(Path.GetDirectoryName(target));
            File.Move(source, target);
        }

        static void SetAside(string name) {
            string target = Path.Combine(appDir, name);
            if (File.Exists(target)) {
                MoveInto(target, Path.Combine(old, name));
            }
        }

        // start.bat goes too: setup writes it as its last step, so the app cannot start on half an upgrade.
        static void Swap(List<string> gone) {
            List<string> files = FilesUnder(staged);
            files.Remove(VersionName);
            files.Add(VersionName);
            // Written whole or not at all: in a list cut off after "config.yaml" of "config.yaml.new", an undo would take the
            // user's file for a new one.
            string list = Path.Combine(work, "files.txt");
            File.WriteAllLines(list + ".part", files.ToArray());
            File.Move(list + ".part", list);
            SetAside(VersionName);
            SetAside("start.bat");
            gone.ForEach(SetAside);
            foreach (string name in files) {
                SetAside(name);
                MoveInto(Path.Combine(staged, name), Path.Combine(appDir, name));
            }
        }

        // The rename is the commit. A virus scanner can hold a file for a moment.
        static void Commit() {
            string done = Path.Combine(appDir, ".upgrade-done-" + Guid.NewGuid().ToString("N"));
            for (int attempt = 1; ; attempt++) {
                try {
                    Directory.Move(work, done);
                    break;
                } catch (IOException) {
                    if (attempt == 20) { throw; }
                    Thread.Sleep(250);
                }
            }
            foreach (string leftover in Directory.GetDirectories(appDir, ".upgrade-done-*")) {
                try { Discard(leftover); } catch (Exception) { /* the next upgrade tries again */ }
            }
        }

        static void Discard(string folder) {
            foreach (string name in FilesUnder(folder)) {
                File.SetAttributes(Path.Combine(folder, name), FileAttributes.Normal);
            }
            Directory.Delete(folder, true);
        }

        // Puts the previous files back. Every step can be repeated, so an interrupted undo is finished by the next run.
        static void Undo() {
            if (!Directory.Exists(work)) {
                return;
            }
            string list = Path.Combine(work, "files.txt");
            foreach (string name in File.Exists(list) ? File.ReadAllLines(list) : new string[0]) {
                string target = Path.Combine(appDir, name);
                if (!File.Exists(Path.Combine(staged, name)) && File.Exists(target)) {
                    MoveInto(target, Path.Combine(staged, name));
                }
            }
            foreach (string name in FilesUnder(old)) {
                MoveInto(Path.Combine(old, name), Path.Combine(appDir, name));
            }
            // The list goes first: with it, a second run would take the restored files for new ones.
            File.Delete(list);
            Discard(work);
        }

        // CommandLineToArgvW quoting: double runs of backslashes before a quote or the closing quote.
        static string QuoteArg(string arg) {
            StringBuilder quoted = new StringBuilder();
            quoted.Append('"');
            int backslashes = 0;
            foreach (char ch in arg) {
                if (ch == '\\') {
                    backslashes++;
                } else if (ch == '"') {
                    quoted.Append('\\', backslashes * 2 + 1).Append('"');
                    backslashes = 0;
                } else {
                    if (backslashes > 0) {
                        quoted.Append('\\', backslashes);
                        backslashes = 0;
                    }
                    quoted.Append(ch);
                }
            }
            if (backslashes > 0) {
                quoted.Append('\\', backslashes * 2);
            }
            quoted.Append('"');
            return quoted.ToString();
        }

        static int RunSetup() {
            Console.WriteLine("Setting up the environment for " + Tag + "...");
            string setupScript = Path.Combine(appDir, "install_dependencies.ps1");
            return Run("powershell.exe", "-NoProfile -ExecutionPolicy Bypass -File " + QuoteArg(setupScript));
        }

        static int RunApp(string[] args) {
            StringBuilder line = new StringBuilder();
            line.Append(QuoteArg(Path.Combine(appDir, "restore_audio_hybrid.py")));
            foreach (string arg in args) {
                line.Append(' ').Append(QuoteArg(arg));
            }
            return Run(pythonExe, line.ToString());
        }

        static int Run(string program, string arguments) {
            ProcessStartInfo info = new ProcessStartInfo { FileName = program, Arguments = arguments, WorkingDirectory = appDir, UseShellExecute = false };
            using (Process process = Process.Start(info)) {
                process.WaitForExit();
                return process.ExitCode;
            }
        }
    }
}
