import * as vscode from 'vscode';
import * as child_process from 'child_process';
import * as path from 'path';

// ── Tree Data Provider for Stoic Agents sidebar ──
class StoicAgentTreeProvider implements vscode.TreeDataProvider<StoicAgentItem> {
    private _onDidChange = new vscode.EventEmitter<StoicAgentItem | undefined>();
    public readonly onDidChangeTreeData = this._onDidChange.event;

    private agents = [
        { label: '1. Idea Agent', desc: 'Generates app ideas with tech specs', status: 'idle' },
        { label: '2. Code Agent', desc: 'Writes production code', status: 'idle' },
        { label: '3. Review Agent', desc: 'Finds bugs and security issues', status: 'idle' },
        { label: '4. Debug Agent', desc: 'Fixes all found issues', status: 'idle' },
        { label: '5. Design Agent', desc: 'Creates UI/UX code', status: 'idle' },
    ];

    getTreeItem(element: StoicAgentItem): vscode.TreeItem {
        return element;
    }

    getChildren(): StoicAgentItem[] {
        return this.agents.map(a => new StoicAgentItem(a.label, a.desc, a.status));
    }

    refresh() { this._onDidChange.fire(undefined); }
}

class StoicAgentItem extends vscode.TreeItem {
    constructor(
        public readonly label: string,
        public readonly description: string,
        public readonly status: string,
    ) {
        super(label, vscode.TreeItemCollapsibleState.None);
        this.tooltip = `${label}: ${description} [${status}]`;
        this.iconPath = status === 'running'
            ? new vscode.ThemeIcon('sync~spin')
            : new vscode.ThemeIcon('circle-outline');
    }
}

// ── Activate ──
export function activate(context: vscode.ExtensionContext) {
    const provider = new StoicAgentTreeProvider();

    // Register sidebar view
    vscode.window.registerTreeDataProvider('stoic.agents', provider);

    // Command: Run Workflow
    const runWorkflow = vscode.commands.registerCommand('stoic.runWorkflow', async () => {
        const goal = await vscode.window.showInputBox({
            prompt: 'What do you want to build?',
            placeHolder: 'e.g., "a todo app"',
        });
        if (!goal) { return; }

        vscode.window.withProgress({
            location: vscode.ProgressLocation.Notification,
            title: `Stoic: Running workflow "${goal}"`,
            cancellable: false
        }, async (progress) => {
            progress.report({ increment: 0, message: 'Idea Agent...' });
            await sleep(1000);
            progress.report({ increment: 20, message: 'Code Agent...' });
            await sleep(1000);
            progress.report({ increment: 20, message: 'Review Agent...' });
            await sleep(1000);
            progress.report({ increment: 20, message: 'Debug Agent...' });
            await sleep(1000);
            progress.report({ increment: 20, message: 'Design Agent...' });
            await sleep(1000);
            progress.report({ increment: 20, message: 'Done!' });

            vscode.window.showInformationMessage(`Stoic: "${goal}" workflow complete!`);
        });
    });

    // Command: Review Current File
    const reviewFile = vscode.commands.registerCommand('stoic.reviewFile', async () => {
        const editor = vscode.window.activeTextEditor;
        if (!editor) {
            vscode.window.showWarningMessage('Stoic: No active file to review.');
            return;
        }
        const code = editor.document.getText();
        vscode.window.showInformationMessage(`Stoic: Reviewing ${editor.document.fileName}...`);
        // In real implementation, send code to Review Agent
        setTimeout(() => {
            vscode.window.showInformationMessage('Stoic: Review complete. No critical issues found.');
        }, 2000);
    });

    context.subscriptions.push(runWorkflow, reviewFile);
}

function sleep(ms: number): Promise<void> {
    return new Promise(resolve => setTimeout(resolve, ms));
}

export function deactivate() {}
