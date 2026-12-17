use std::time::Duration;
use thiserror::Error;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::time::timeout;

#[allow(unused, clippy::enum_variant_names)]
#[derive(Error, Debug)]
pub enum TCPStoreError {
    #[error("IO error: {0}")]
    IOError(#[from] std::io::Error),

    #[error("Timeout error")]
    TimeoutError(#[from] tokio::time::error::Elapsed),

    #[error("Connection error: {0}")]
    ConnectionError(String),

    #[error("Handler error: {0}")]
    HandlerError(String),
}

#[allow(unused, non_camel_case_types, clippy::upper_case_acronyms)]
#[repr(u8)]
pub enum QueryType {
    VALIDATE = 0,
    SET = 1,
    COMPARE_SET = 2,
    GET = 3,
    ADD = 4,
    CHECK = 5,
    WAIT = 6,
    GETNUMKEYS = 7,
    DELETE_KEY = 8,
    APPEND = 9,
    MULTI_GET = 10,
    MULTI_SET = 11,
    CANCEL_WAIT = 12,
    PING = 13,
}

async fn handshake(
    stream: &mut (impl AsyncRead + AsyncWrite + Unpin),
) -> Result<(), TCPStoreError> {
    // PyTorch 2.9 libuv consumes the first-command flag before it has read the
    // magic number. Sending VALIDATE alone can make the next read fail.
    let mut request = [0u8; 10];
    request[0] = QueryType::VALIDATE as u8;
    request[1..5].copy_from_slice(&0x3C85F7CE_u32.to_le_bytes());
    request[5] = QueryType::PING as u8;
    // The remaining four bytes are the ping nonce (zero).
    stream.write_all(&request).await?;
    if stream.read_u32_le().await? != 0 {
        return Err(TCPStoreError::HandlerError("TCPStore ping mismatch".into()));
    }
    Ok(())
}

pub struct TCPStore {
    endpoint: String,
    keyprefix: String,
    timeout_duration: Option<Duration>,
}

#[allow(unused)]
impl TCPStore {
    /// Create a new TCPStore instance
    pub fn new(endpoint: String) -> Self {
        TCPStore {
            endpoint,
            keyprefix: "/".to_string(),
            timeout_duration: Some(Duration::from_secs(5)), // Default timeout
        }
    }

    /// Set connection timeout
    pub fn with_timeout(mut self, timeout_duration: Duration) -> Self {
        self.timeout_duration = Some(timeout_duration);
        self
    }

    /// Set no timeout
    pub fn with_no_timeout(mut self) -> Self {
        self.timeout_duration = None;
        self
    }

    /// Set key prefix sent before each key (PyTorch rendezvous store uses ``""``).
    pub fn with_key_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.keyprefix = prefix.into();
        self
    }

    /// Connect to the target server
    async fn connect(&self) -> Result<TcpStream, TCPStoreError> {
        let connect_future = TcpStream::connect(&self.endpoint);

        let stream = match self.timeout_duration {
            Some(duration) => timeout(duration, connect_future).await?,
            None => connect_future.await,
        }?;
        stream.set_nodelay(true)?;
        Ok(stream)
    }

    /// Send a request and receive a response using the provided handler
    pub async fn run<T, H, F>(&self, handler: H) -> Result<T, TCPStoreError>
    where
        H: FnOnce(TcpStream) -> F,
        F: std::future::Future<Output = Result<T, TCPStoreError>>,
    {
        // Create a new connection (short-lived)
        let stream = self.connect().await?;

        let operation_timeout = Duration::from_secs(10); // Adjust timeout as needed
                                                         // handler(stream).await
        let result = match timeout(operation_timeout, handler(stream)).await {
            Ok(result) => result?,
            Err(elapsed_error) => return Err(TCPStoreError::TimeoutError(elapsed_error)),
        };

        Ok(result)
    }

    async fn validate_connection(&self, mut stream: TcpStream) -> Result<TcpStream, TCPStoreError> {
        use std::io::ErrorKind;

        // TCP may still split a single write. Retry only a dropped handshake,
        // before any GET or SET has been sent, within the operation timeout.
        match handshake(&mut stream).await {
            Err(TCPStoreError::IOError(err))
                if matches!(
                    err.kind(),
                    ErrorKind::ConnectionReset | ErrorKind::UnexpectedEof | ErrorKind::BrokenPipe
                ) =>
            {
                stream = self.connect().await?;
                handshake(&mut stream).await?;
            }
            result => result?,
        }
        Ok(stream)
    }

    pub async fn set(&self, key: &str, value: &str) -> Result<(), TCPStoreError> {
        self.run(|stream| async move {
            let mut stream = self.validate_connection(stream).await?;
            stream.write_u8(QueryType::SET as u8).await?;
            stream
                .write_u64_le((key.len() + self.keyprefix.len()) as u64)
                .await?;
            stream.write_all(self.keyprefix.as_bytes()).await?;
            stream.write_all(key.as_bytes()).await?;
            stream.write_u64_le(value.len() as u64).await?;
            stream.write_all(value.as_bytes()).await?;
            Ok(())
        })
        .await
    }

    pub async fn get(&self, key: &str) -> Result<String, TCPStoreError> {
        self.run(|stream| async move {
            let mut stream = self.validate_connection(stream).await?;
            stream.write_u8(QueryType::GET as u8).await?;
            stream
                .write_u64_le((key.len() + self.keyprefix.len()) as u64)
                .await?;
            stream.write_all(self.keyprefix.as_bytes()).await?;
            stream.write_all(key.as_bytes()).await?;

            // Read the response
            let len = stream.read_u64_le().await?;
            let mut buffer = vec![0; len as usize]; // Adjust size as needed

            let readlen = stream.read_exact(&mut buffer).await?;
            if readlen as u64 != len {
                return Err(TCPStoreError::HandlerError(
                    "Failed to read the expected number of bytes".to_string(),
                ));
            }
            let value = String::from_utf8_lossy(&buffer[..readlen]).to_string();

            Ok(value)
        })
        .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::pin::Pin;
    use std::task::{Context, Poll};

    #[derive(Default)]
    struct RecordedWrites(Vec<Vec<u8>>);

    impl AsyncWrite for RecordedWrites {
        fn poll_write(
            mut self: Pin<&mut Self>,
            _: &mut Context<'_>,
            bytes: &[u8],
        ) -> Poll<std::io::Result<usize>> {
            self.0.push(bytes.to_vec());
            Poll::Ready(Ok(bytes.len()))
        }

        fn poll_flush(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<std::io::Result<()>> {
            Poll::Ready(Ok(()))
        }

        fn poll_shutdown(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<std::io::Result<()>> {
            Poll::Ready(Ok(()))
        }
    }

    #[test]
    fn handshake_sends_a_complete_validation_frame_and_checks_pong() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        runtime.block_on(async {
            let mut stream = tokio::io::join(&[0u8; 4][..], RecordedWrites::default());
            handshake(&mut stream).await.unwrap();
            let (_, writes) = stream.into_inner();
            assert_eq!(writes.0, [vec![0, 0xce, 0xf7, 0x85, 0x3c, 13, 0, 0, 0, 0]]);

            let mut bad_reply = tokio::io::join(&[1u8; 4][..], Vec::new());
            assert!(matches!(
                handshake(&mut bad_reply).await,
                Err(TCPStoreError::HandlerError(_))
            ));
        });
    }
}
