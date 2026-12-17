import type {
	IAuthenticateGeneric,
	ICredentialTestRequest,
	ICredentialType,
	INodeProperties,
} from 'n8n-workflow';

export class UnleakApi implements ICredentialType {
	name = 'unleakApi';

	displayName = 'Unleak API';

	documentationUrl = 'https://github.com/shivemn/UnLeak/blob/main/docs/integrations.md#n8n';

	properties: INodeProperties[] = [
		{
			displayName: 'Server URL',
			name: 'server',
			type: 'string',
			default: '',
			placeholder: 'https://unleak.example.org',
			description: 'The address of your Unleak server',
			required: true,
		},
		{
			displayName: 'Access Token',
			name: 'token',
			type: 'string',
			typeOptions: { password: true },
			default: '',
			description:
				'Only if your Unleak server sits behind a gateway that asks for one: sent as "Authorization: Bearer <token>"',
		},
	];

	authenticate: IAuthenticateGeneric = {
		type: 'generic',
		properties: {
			headers: { Authorization: '={{$credentials.token ? "Bearer " + $credentials.token : ""}}' },
		},
	};

	test: ICredentialTestRequest = {
		request: { baseURL: '={{$credentials.server.replace(/\\/+$/, "")}}', url: '/healthz' },
	};
}
