interface ApiResponse<T> {
    data: T;
    status: number;
    message: string;
}

export function parseResponse<T>(resp: ApiResponse<T>): T {
    if (resp.status !== 200) {
        throw new Error(`API error: ${resp.message}`);
    }
    return resp.data;
}
