import type {
	IDataObject,
	IExecuteFunctions,
	IHttpRequestOptions,
	INodeExecutionData,
	INodeType,
	INodeTypeDescription,
} from 'n8n-workflow';
import { NodeOperationError, sleep } from 'n8n-workflow';

/**
 * Unleak for n8n: remove personal data from files and text, and check what a file gives away,
 * using your own Unleak server. Documents and photos go through /v1/quick; video, audio and long
 * scans fall back to a job that is polled until ready.
 */

const JOB_TIMEOUT_MS = 30 * 60 * 1000;
const EXT: Record<string, string> = {
	'application/pdf': 'pdf', 'image/jpeg': 'jpg', 'image/png': 'png', 'image/webp': 'webp', 'image/tiff': 'tif',
	'video/mp4': 'mp4', 'video/quicktime': 'mov', 'video/webm': 'webm', 'video/x-matroska': 'mkv',
};

interface Answer {
	body: Buffer;
	headers: Record<string, string>;
	statusCode: number;
}

function multipart(file: Buffer, fileName: string, fields: Record<string, string>): { body: Buffer; type: string } {
	const boundary = `unleak${Date.now().toString(16)}${Math.random().toString(16).slice(2)}`;
	const safe = fileName.replace(/["\r\n]/g, '_');
	const parts: Buffer[] = [];
	for (const [name, value] of Object.entries(fields)) {
		parts.push(Buffer.from(`--${boundary}\r\nContent-Disposition: form-data; name="${name}"\r\n\r\n${value}\r\n`));
	}
	parts.push(Buffer.from(`--${boundary}\r\nContent-Disposition: form-data; name="file"; filename="${safe}"\r\n` +
		'Content-Type: application/octet-stream\r\n\r\n'));
	parts.push(file, Buffer.from(`\r\n--${boundary}--\r\n`));
	return { body: Buffer.concat(parts), type: `multipart/form-data; boundary=${boundary}` };
}

function json(answer: Answer): IDataObject {
	try {
		return JSON.parse(answer.body.toString('utf8')) as IDataObject;
	} catch {
		return {};
	}
}

function why(answer: Answer): string {
	const detail = json(answer).detail;
	if (answer.statusCode === 415) return 'Unleak does not read this kind of file';
	return typeof detail === 'string' ? detail : `the Unleak server answered ${answer.statusCode}`;
}

function renamed(name: string, type: string, suffix: string): string {
	const dot = name.lastIndexOf('.');
	const stem = dot > 0 ? name.slice(0, dot) : name;
	const ext = EXT[type] ?? (dot > 0 ? name.slice(dot + 1) : 'bin');
	return `${stem}.${suffix}.${ext}`;
}

function where(location: IDataObject | undefined): string {
	return String(location?.part ?? '').replace(/:/g, ' ').replace(/_/g, ' ');
}

export class Unleak implements INodeType {
	description: INodeTypeDescription = {
		displayName: 'Unleak',
		name: 'unleak',
		icon: 'file:unleak.svg',
		group: ['transform'],
		version: 1,
		subtitle: '={{$parameter["operation"]}}',
		description: 'Remove personal data from files and text, and check what a file gives away',
		defaults: { name: 'Unleak' },
		inputs: ['main'],
		outputs: ['main'],
		usableAsTool: true,
		credentials: [{ name: 'unleakApi', required: true }],
		properties: [
			{
				displayName: 'Operation',
				name: 'operation',
				type: 'options',
				noDataExpression: true,
				options: [
					{
						name: 'Redact File',
						value: 'redactFile',
						action: 'Redact a file',
						description: 'Remove personal data from a document, photo, video or recording, and check the result',
					},
					{
						name: 'Check File',
						value: 'checkFile',
						action: 'Check a file',
						description: 'Find what a file gives away, visible or hidden, without changing it',
					},
					{
						name: 'Redact Text',
						value: 'redactText',
						action: 'Redact text',
						description: 'Remove personal data from text',
					},
				],
				default: 'redactFile',
			},
			{
				displayName: 'Input Binary Field',
				name: 'binaryPropertyName',
				type: 'string',
				default: 'data',
				required: true,
				description: 'The binary field holding the file',
				displayOptions: { show: { operation: ['redactFile', 'checkFile'] } },
			},
			{
				displayName: 'Output Binary Field',
				name: 'outputBinaryPropertyName',
				type: 'string',
				default: 'data',
				description: 'The binary field to put the redacted file in',
				displayOptions: { show: { operation: ['redactFile'] } },
			},
			{
				displayName: 'Text',
				name: 'text',
				type: 'string',
				typeOptions: { rows: 4 },
				default: '',
				displayOptions: { show: { operation: ['redactText'] } },
			},
			{
				displayName: 'Options',
				name: 'options',
				type: 'collection',
				placeholder: 'Add Option',
				default: {},
				displayOptions: { show: { operation: ['redactFile', 'redactText'] } },
				options: [
					{
						displayName: 'Keep Last Four Aadhaar Digits',
						name: 'keepLastFourAadhaar',
						type: 'boolean',
						default: false,
						description: 'Whether to leave the last four digits of Aadhaar numbers, as on a masked Aadhaar',
					},
					{
						displayName: 'Find Names and Addresses',
						name: 'names',
						type: 'boolean',
						default: false,
						description: 'Whether to also find names and addresses (slower; goes through a job)',
					},
				],
			},
		],
	};

	async execute(this: IExecuteFunctions): Promise<INodeExecutionData[][]> {
		const items = this.getInputData();
		const credentials = await this.getCredentials('unleakApi');
		const server = String(credentials.server).replace(/\/+$/, '');
		const out: INodeExecutionData[] = [];

		const ask = async (options: Partial<IHttpRequestOptions> & { url: string }): Promise<Answer> => {
			const answer = await this.helpers.httpRequestWithAuthentication.call(this, 'unleakApi', {
				method: 'GET',
				...options,
				url: `${server}${options.url}`,
				encoding: 'arraybuffer',
				returnFullResponse: true,
				ignoreHttpStatusErrors: true,
				timeout: 10 * 60 * 1000,
			} as IHttpRequestOptions);
			return { body: Buffer.from(answer.body ?? []), headers: answer.headers ?? {}, statusCode: answer.statusCode };
		};

		const post = async (url: string, file: Buffer, fileName: string, fields: Record<string, string>) => {
			const form = multipart(file, fileName, fields);
			return ask({ url, method: 'POST', body: form.body, headers: { 'Content-Type': form.type } });
		};

		// Documents and photos: at once. Video, audio, long scans and names: a job.
		const redact = async (i: number, file: Buffer, fileName: string, options: IDataObject) => {
			const fields = { partial_aadhaar: String(Boolean(options.keepLastFourAadhaar)) };
			if (!options.names) {
				const quick = await post('/v1/quick', file, fileName, fields);
				if (quick.statusCode === 200) {
					return { file: quick.body, type: String(quick.headers['content-type'] ?? '').split(';')[0],
						removed: Number(quick.headers['x-unleak-edits'] ?? 0),
						stillFound: Number(quick.headers['x-unleak-leaks'] ?? 0) };
				}
				if (!(quick.statusCode === 422 && why(quick).includes('POST /v1/jobs'))) {
					throw new NodeOperationError(this.getNode(), `Not redacted: ${why(quick)}`, { itemIndex: i });
				}
			}
			const started = await post('/v1/jobs', file, fileName, { ...fields, names: String(Boolean(options.names)) });
			if (started.statusCode !== 202) {
				throw new NodeOperationError(this.getNode(), `Not redacted: ${why(started)}`, { itemIndex: i });
			}
			let job = json(started);
			const until = Date.now() + JOB_TIMEOUT_MS;
			let wait = 1000;
			while (!['ready', 'failed', 'expired', 'destroyed'].includes(String(job.state))) {
				if (Date.now() > until) {
					throw new NodeOperationError(this.getNode(), 'The Unleak server took too long', { itemIndex: i });
				}
				await sleep(wait);
				wait = Math.min(wait * 1.5, 5000);
				job = json(await ask({ url: `/v1/jobs/${job.id}` }));
			}
			if (job.state !== 'ready') {
				throw new NodeOperationError(this.getNode(), `Not redacted: ${job.error ?? `the job ${job.state}`}`,
					{ itemIndex: i });
			}
			const got = await ask({ url: String(job.download) });
			if (got.statusCode !== 200) {
				throw new NodeOperationError(this.getNode(), `Not redacted: ${why(got)}`, { itemIndex: i });
			}
			const summary = (job.summary ?? {}) as IDataObject;
			return { file: got.body, type: String(got.headers['content-type'] ?? '').split(';')[0],
				removed: Number(summary.edits ?? 0), stillFound: 0 };
		};

		for (let i = 0; i < items.length; i++) {
			try {
				const operation = this.getNodeParameter('operation', i) as string;
				if (operation === 'redactText') {
					const text = this.getNodeParameter('text', i) as string;
					const options = this.getNodeParameter('options', i, {}) as IDataObject;
					if (!text.trim()) {
						out.push({ json: { text, removed: 0, stillFound: 0 }, pairedItem: { item: i } });
						continue;
					}
					const done = await redact(i, Buffer.from(text, 'utf8'), 'text.txt', options);
					out.push({ json: { text: done.file.toString('utf8'), removed: done.removed,
						stillFound: done.stillFound }, pairedItem: { item: i } });
					continue;
				}
				const field = this.getNodeParameter('binaryPropertyName', i) as string;
				const binary = this.helpers.assertBinaryData(i, field);
				const data = await this.helpers.getBinaryDataBuffer(i, field);
				const fileName = binary.fileName ?? 'file';
				if (operation === 'checkFile') {
					const answer = await post('/v1/verify', data, fileName, {});
					if (answer.statusCode !== 200) {
						throw new NodeOperationError(this.getNode(), `Not checked: ${why(answer)}`, { itemIndex: i });
					}
					const report = json(answer);
					const findings = ((report.findings ?? []) as IDataObject[])
						.filter((f) => f.type !== 'not_checked')
						.map((f) => ({ type: f.type, severity: f.severity, detail: f.detail,
							where: where(f.location as IDataObject), preview: f.preview }));
					const visible = findings.filter((f) => f.type === 'remaining_pii').length;
					out.push({
						json: { fileName, clean: report.leaks === 0 && visible === 0, hiddenLeaks: report.leaks,
							visiblePersonalData: visible, findings },
						binary: items[i].binary,
						pairedItem: { item: i },
					});
					continue;
				}
				const options = this.getNodeParameter('options', i, {}) as IDataObject;
				const target = this.getNodeParameter('outputBinaryPropertyName', i, 'data') as string;
				const done = await redact(i, data, fileName, options);
				const type = done.type || binary.mimeType;
				const prepared = await this.helpers.prepareBinaryData(done.file, renamed(fileName, type, 'redacted'), type);
				out.push({
					json: { fileName: prepared.fileName, removed: done.removed, stillFound: done.stillFound },
					binary: { ...(items[i].binary ?? {}), [target]: prepared },
					pairedItem: { item: i },
				});
			} catch (error) {
				if (this.continueOnFail()) {
					out.push({ json: { error: (error as Error).message }, pairedItem: { item: i } });
					continue;
				}
				throw error;
			}
		}
		return [out];
	}
}
